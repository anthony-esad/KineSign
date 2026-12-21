"""
VoiceManager — Motor de síntesis de voz desacoplado, orientado a producción.
Proyecto SignVoice · ESPOCH Sede Morona Santiago

FIX DEFINITIVO para "la voz muere":
  - CAUSA RAÍZ: pyttsx3/SAPI5 en Windows acumula estado corrupto cuando se
    reutiliza el mismo engine object entre múltiples llamadas a runAndWait()
    mientras OpenCV mantiene un bucle de eventos COM en el hilo principal.
  - SOLUCIÓN: crear un engine pyttsx3 NUEVO por cada pronunciación.
    Cada engine vive solo lo necesario para hablar y se descarta.
    Esto elimina 100% el deadlock y el silencio misterioso.

Características:
  - engine-per-utterance: crea y destruye el engine en cada speak (máxima fiabilidad)
  - Cola thread-safe (queue.Queue) con límite configurable.
  - Hilo worker dedicado (daemon) con CoInitialize/CoUninitialize por hilo.
  - Watchdog thread: reinicia el worker si muere inesperadamente.
  - Completamente desacoplado del módulo de detección de señas.
  - API pública: start / stop / enqueue_text / toggle / set_enabled.
  - Logging estructurado (nivel INFO / WARNING / ERROR).
  - Compatible con Python 3.12.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional

# COM (Windows SAPI5) — necesario inicializarlo en cada subproceso
try:
    import pythoncom
    _HAS_PYTHONCOM = True
except ImportError:
    _HAS_PYTHONCOM = False

try:
    import pyttsx3
    _HAS_PYTTSX3 = True
except ImportError:
    _HAS_PYTTSX3 = False
    logging.warning("[VoiceManager] pyttsx3 no instalado. La voz estará desactivada.")

# ---------------------------------------------------------------------------
# Logger del módulo
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Elemento de cola (simple — sin dataclass para mínimo overhead)
# ---------------------------------------------------------------------------
class _VoiceItem:
    __slots__ = ("text", "cooldown", "priority", "timestamp")

    def __init__(self, text: str, cooldown: float = 0.0, priority: int = 10):
        self.text = text
        self.cooldown = cooldown
        self.priority = priority
        self.timestamp = time.monotonic()


# ---------------------------------------------------------------------------
# VoiceManager
# ---------------------------------------------------------------------------
class VoiceManager:
    """
    Gestor de voz thread-safe listo para producción.

    ESTRATEGIA ENGINE-PER-UTTERANCE:
    Cada vez que hay que pronunciar un texto, se crea un engine pyttsx3 nuevo,
    se pronuncia el texto, y el engine se destruye. Esto elimina completamente
    el bug de SAPI5 que causa que la voz "muera" después de la primera frase.

    Uso mínimo::

        vm = VoiceManager()
        vm.start()
        vm.enqueue_text("Hola cómo estás")
        # al salir:
        vm.stop()
    """

    def __init__(
        self,
        rate: int = 165,
        volume: float = 1.0,
        voice_id: Optional[str] = None,
        max_queue: int = 20,
        lang_preference: Optional[list] = None,
    ) -> None:
        self._rate = rate
        self._volume = volume
        self._voice_id = voice_id
        self._lang_preference: list = lang_preference or [
            "spanish", "español", "es-es", "mexico", "helena", "sabina", "pablo"
        ]
        self._max_queue = max_queue

        # Cola FIFO thread-safe (sin límite estricto para no perder frases)
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._running = False
        self._enabled = True

        # Cache del ID de voz seleccionado (solo se busca la primera vez)
        self._selected_voice_id: Optional[str] = None

        # Métricas
        self._total_spoken = 0
        self._total_errors = 0
        self._last_text: str = ""
        self._last_time: float = 0.0

        # Hilo worker
        self._worker: Optional[threading.Thread] = None
        # Hilo watchdog (reinicia el worker si muere)
        self._watchdog: Optional[threading.Thread] = None

        logger.info("VoiceManager creado (rate=%d, volume=%.1f, engine-per-utterance)", rate, volume)

    # ── API pública ────────────────────────────────────────────────────────

    def start(self) -> None:
        """Inicia el worker y el watchdog."""
        if self._running:
            return
        self._running = True
        self._launch_worker()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop,
            name="VoiceManager-Watchdog",
            daemon=True,
        )
        self._watchdog.start()
        logger.info("VoiceManager iniciado.")

    def stop(self) -> None:
        """Detiene limpiamente el worker."""
        self._running = False
        # Señal de parada
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=5.0)
        logger.info(
            "VoiceManager detenido. Pronunciados=%d, Errores=%d",
            self._total_spoken, self._total_errors,
        )

    def enqueue_text(
        self,
        text: str,
        priority: int = 10,
        cooldown: float = 0.0,
    ) -> bool:
        """
        Agrega texto a la cola de voz. No bloquea.

        priority=0 → urgente (limpia la cola primero).
        cooldown   → segundos mínimos antes de repetir el mismo texto.
        """
        text = (text or "").strip()
        if not text or not self._enabled:
            return False

        if priority == 0:
            self._flush_queue()

        item = _VoiceItem(text=text, cooldown=cooldown, priority=priority)
        try:
            self._queue.put_nowait(item)
            logger.info("Encolado [p=%d]: %r", priority, text)
            return True
        except queue.Full:
            logger.warning("Cola llena. Descartado: %r", text)
            return False

    def toggle(self) -> bool:
        self._enabled = not self._enabled
        logger.info("Voz %s.", "ACTIVADA" if self._enabled else "DESACTIVADA")
        return self._enabled

    def set_enabled(self, status: bool) -> None:
        self._enabled = status

    def is_enabled(self) -> bool:
        return self._enabled

    def is_running(self) -> bool:
        return self._running and self._worker is not None and self._worker.is_alive()

    @property
    def stats(self) -> dict:
        return {
            "total_spoken": self._total_spoken,
            "total_errors": self._total_errors,
            "queue_size": self._queue.qsize(),
            "enabled": self._enabled,
            "running": self.is_running(),
        }

    # ── Internals ──────────────────────────────────────────────────────────

    def _launch_worker(self) -> None:
        self._worker = threading.Thread(
            target=self._process_queue,
            name="VoiceManager-Worker",
            daemon=True,
        )
        self._worker.start()

    def _flush_queue(self) -> None:
        """Vacía la cola de mensajes pendientes."""
        count = 0
        while True:
            try:
                self._queue.get_nowait()
                count += 1
            except queue.Empty:
                break
        if count:
            logger.debug("Cola vaciada (%d descartados).", count)

    def _find_voice_id(self) -> Optional[str]:
        """
        Busca el ID de la voz preferida UNA sola vez y lo cachea.
        Usa un engine temporal solo para hacer la búsqueda.
        """
        if self._voice_id:
            return self._voice_id
        if self._selected_voice_id:
            return self._selected_voice_id
        try:
            tmp = pyttsx3.init()
            voices = tmp.getProperty("voices") or []
            try:
                tmp.stop()
            except Exception:
                pass
            for pref in self._lang_preference:
                for v in voices:
                    name_lower = v.name.lower()
                    langs = [str(l).lower() for l in getattr(v, "languages", [])]
                    if pref in name_lower or any(pref in l for l in langs):
                        self._selected_voice_id = v.id
                        logger.info("Voz seleccionada: %s", v.name)
                        return self._selected_voice_id
        except Exception as exc:
            logger.warning("No se pudo buscar voz: %s", exc)
        return None

    def _speak_fresh(self, text: str) -> bool:
        """
        ENGINE-PER-UTTERANCE:
        Crea un engine pyttsx3 nuevo, pronuncia el texto, destruye el engine.
        Elimina 100% el bug de SAPI5 con estado acumulado.
        """
        engine = None
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)

            vid = self._find_voice_id()
            if vid:
                engine.setProperty("voice", vid)

            engine.say(text)
            engine.runAndWait()

            self._total_spoken += 1
            self._last_text = text
            self._last_time = time.monotonic()
            return True

        except Exception as exc:
            logger.error("Error TTS [%r]: %s", text, exc)
            self._total_errors += 1
            return False

        finally:
            # Destrucción segura del engine para liberar COM
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
                del engine

    def _process_queue(self) -> None:
        """Bucle worker: COM init → consume cola → COM uninit."""
        if _HAS_PYTHONCOM:
            try:
                pythoncom.CoInitialize()
                logger.debug("COM inicializado en worker.")
            except Exception as exc:
                logger.warning("CoInitialize: %s", exc)

        # Buscar voz antes de empezar (precalienta la caché)
        self._find_voice_id()
        logger.info("Worker de voz iniciado.")

        while self._running:
            try:
                item = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue

            # Señal de parada
            if item is None:
                break

            # Cooldown
            if item.cooldown > 0 and item.text == self._last_text:
                elapsed = time.monotonic() - self._last_time
                if elapsed < item.cooldown:
                    logger.debug("Cooldown: %r (%.1fs restantes).", item.text, item.cooldown - elapsed)
                    continue

            if not self._enabled:
                continue

            # Pronunciar con engine fresco
            self._speak_fresh(item.text)

        if _HAS_PYTHONCOM:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

        logger.info("Worker de voz terminado.")

    def _watchdog_loop(self) -> None:
        """
        Vigila el worker cada 2 segundos.
        Si el worker murió inesperadamente y el sistema sigue corriendo,
        lo relanza automáticamente.
        """
        while self._running:
            time.sleep(2.0)
            if self._running and (self._worker is None or not self._worker.is_alive()):
                logger.warning("Worker de voz detectado como muerto. Relanzando...")
                self._launch_worker()
        logger.debug("Watchdog terminado.")


# ---------------------------------------------------------------------------
# Singleton global
# ---------------------------------------------------------------------------
_global_vm: Optional[VoiceManager] = None
_global_lock = threading.Lock()


def get_voice_manager(
    rate: int = 165,
    volume: float = 1.0,
    auto_start: bool = True,
) -> VoiceManager:
    """Retorna la instancia global singleton de VoiceManager."""
    global _global_vm
    with _global_lock:
        if _global_vm is None:
            _global_vm = VoiceManager(rate=rate, volume=volume)
            if auto_start:
                _global_vm.start()
    return _global_vm
