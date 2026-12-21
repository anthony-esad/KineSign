"""
VoiceManagerPro — Motor de síntesis de voz avanzado para producción.
Proyecto SignVoice · ESPOCH Sede Morona Santiago

Características avanzadas:
  - Edge-TTS (Microsoft Neural Voices via asyncio).
  - Fallback automático a pyttsx3 si edge-tts no está disponible.
  - Cola priorizada (asyncio.PriorityQueue).
  - Caché LRU de frases generadas (ahorra latencia en frases repetidas).
  - Cancelación segura de síntesis en curso.
  - Reintentos automáticos con backoff exponencial.
  - Limpieza automática de cola (TTL por mensaje).
  - Métricas de rendimiento en tiempo real.
  - Monitoreo de memoria (psutil, opcional).
  - Logs estructurados con contexto (texto, latencia, motor).
  - Compatible con Python 3.12.
"""

from __future__ import annotations

import asyncio
import functools
import io
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Callable

# ── Dependencias opcionales ────────────────────────────────────────────────
try:
    import edge_tts
    _HAS_EDGE_TTS = True
except ImportError:
    _HAS_EDGE_TTS = False

try:
    import pyttsx3
    _HAS_PYTTSX3 = True
except ImportError:
    _HAS_PYTTSX3 = False

try:
    import pythoncom
    _HAS_PYTHONCOM = True
except ImportError:
    _HAS_PYTHONCOM = False

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

try:
    import pygame
    pygame.mixer.init()
    _HAS_PYGAME = True
except Exception:
    _HAS_PYGAME = False

# ── Logger ─────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(_h)
    logger.setLevel(logging.DEBUG)

# ── Voz edge-tts predeterminada (neural en español) ───────────────────────
EDGE_TTS_DEFAULT_VOICE = "es-MX-DaliaNeural"
EDGE_TTS_FALLBACK_VOICES = [
    "es-ES-ElviraNeural",
    "es-AR-ElenaNeural",
    "es-CO-SalomeNeural",
]

# ── Caché LRU (texto → audio bytes) ───────────────────────────────────────
_CACHE_MAX = 50          # máximo de frases cacheadas


class _LRUCache:
    """Caché LRU simple y thread-safe para audio generado."""

    def __init__(self, maxsize: int = _CACHE_MAX) -> None:
        from collections import OrderedDict
        self._store: "OrderedDict[str, bytes]" = OrderedDict()
        self._max = maxsize
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[bytes]:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self.hits += 1
                return self._store[key]
            self.misses += 1
            return None

    def set(self, key: str, value: bytes) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = value
            if len(self._store) > self._max:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": (
                    self.hits / (self.hits + self.misses)
                    if (self.hits + self.misses) > 0
                    else 0.0
                ),
            }


# ── Elemento de cola ───────────────────────────────────────────────────────
@dataclass(order=True)
class _ProItem:
    priority: int = field(compare=True)   # 0 = urgente, 10 = normal
    timestamp: float = field(compare=False)
    text: str = field(compare=False)
    ttl: float = field(compare=False, default=10.0)   # segundos hasta expirar
    retries: int = field(compare=False, default=2)
    cancel_event: asyncio.Event = field(compare=False, default_factory=asyncio.Event)

    @property
    def expired(self) -> bool:
        return (time.monotonic() - self.timestamp) > self.ttl


# ── Métricas ───────────────────────────────────────────────────────────────
@dataclass
class _Metrics:
    total_spoken: int = 0
    total_errors: int = 0
    total_retried: int = 0
    total_expired: int = 0
    total_cached: int = 0
    latency_sum: float = 0.0
    latency_count: int = 0

    def record_latency(self, seconds: float) -> None:
        self.latency_sum += seconds
        self.latency_count += 1

    @property
    def avg_latency(self) -> float:
        return (self.latency_sum / self.latency_count) if self.latency_count > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "total_spoken": self.total_spoken,
            "total_errors": self.total_errors,
            "total_retried": self.total_retried,
            "total_expired": self.total_expired,
            "total_cached": self.total_cached,
            "avg_latency_s": round(self.avg_latency, 3),
        }


# ── VoiceManagerPro ────────────────────────────────────────────────────────
class VoiceManagerPro:
    """
    Motor de voz de producción con Edge-TTS, asyncio, caché, prioridades,
    reintentos automáticos, limpieza de TTL, métricas y monitoreo de memoria.

    Uso mínimo::

        pro = VoiceManagerPro()
        pro.start()
        pro.enqueue("Hola cómo estás")
        # al salir:
        pro.stop()

    Parámetros
    ----------
    voice : str
        Voz Edge-TTS a utilizar.
    rate : str
        Ajuste de velocidad para Edge-TTS, ej. "+10%", "-5%".
    pyttsx3_rate : int
        Velocidad (WPM) para fallback pyttsx3.
    volume : float
        Volumen [0.0 – 1.0] para fallback pyttsx3.
    max_queue : int
        Límite máximo de la cola de prioridad.
    cache_size : int
        Máximo de frases en caché LRU.
    on_speak : Callable | None
        Callback opcional llamado justo antes de pronunciar cada frase.
    """

    def __init__(
        self,
        voice: str = EDGE_TTS_DEFAULT_VOICE,
        rate: str = "+0%",
        pyttsx3_rate: int = 180,
        volume: float = 1.0,
        max_queue: int = 30,
        cache_size: int = _CACHE_MAX,
        on_speak: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._voice = voice
        self._edge_rate = rate
        self._pyttsx3_rate = pyttsx3_rate
        self._volume = volume
        self._max_queue = max_queue
        self._on_speak = on_speak

        self._enabled = True
        self._running = False

        # Cola asyncio (prioridad) expuesta a través de un adaptador thread-safe
        self._async_queue: Optional[asyncio.PriorityQueue] = None
        self._cancel_current: Optional[asyncio.Event] = None

        # Caché de audio
        self._cache = _LRUCache(maxsize=cache_size)

        # Métricas
        self._metrics = _Metrics()

        # Hilo que aloja el event loop de asyncio
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

        # Evento de control para start/stop
        self._stop_event: Optional[asyncio.Event] = None

        # pyttsx3 fallback (thread-safe, usado fuera del event loop)
        self._pyttsx3_engine: Optional[object] = None
        self._pyttsx3_lock = threading.Lock()

        # Métricas de memoria
        self._proc = psutil.Process(os.getpid()) if _HAS_PSUTIL else None

        logger.info(
            "VoiceManagerPro creado | edge-tts=%s, pyttsx3=%s, pygame=%s",
            _HAS_EDGE_TTS, _HAS_PYTTSX3, _HAS_PYGAME,
        )

    # ── API pública (thread-safe) ──────────────────────────────────────────

    def start(self) -> None:
        """Lanza el event loop asyncio en un hilo daemon."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            name="VoiceManagerPro-Loop",
            daemon=True,
        )
        self._thread.start()
        # Esperar a que el loop esté listo
        for _ in range(40):
            if self._loop is not None:
                break
            time.sleep(0.05)
        logger.info("VoiceManagerPro iniciado.")

    def stop(self) -> None:
        """Detiene el motor limpiamente."""
        self._running = False
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(
                lambda: self._stop_event.set() if self._stop_event else None
            )
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("VoiceManagerPro detenido. %s", self._metrics.to_dict())

    def enqueue(
        self,
        text: str,
        priority: int = 10,
        ttl: float = 10.0,
        retries: int = 2,
    ) -> bool:
        """
        Encola texto para síntesis.

        Parámetros
        ----------
        text : str     Texto a pronunciar.
        priority : int 0 = urgente, 10 = normal.
        ttl : float    Tiempo de vida del mensaje en cola (segundos).
        retries : int  Número de reintentos en caso de error.

        Retorna True si fue encolado.
        """
        text = (text or "").strip()
        if not text or not self._enabled or not self._loop:
            return False

        item = _ProItem(
            priority=priority,
            timestamp=time.monotonic(),
            text=text,
            ttl=ttl,
            retries=retries,
            cancel_event=asyncio.Event(),
        )

        # Prioridad urgente → cancelar síntesis en curso
        if priority == 0 and self._cancel_current:
            self._loop.call_soon_threadsafe(self._cancel_current.set)

        try:
            self._loop.call_soon_threadsafe(
                lambda i=item: asyncio.ensure_future(self._enqueue_async(i), loop=self._loop)
            )
            logger.info("Encolado [p=%d, ttl=%.1fs]: %r", priority, ttl, text)
            return True
        except Exception as exc:
            logger.error("Error al encolar: %s", exc)
            return False

    def cancel_current(self) -> None:
        """Cancela la síntesis en curso si la hay."""
        if self._cancel_current and self._loop:
            self._loop.call_soon_threadsafe(self._cancel_current.set)
            logger.info("Síntesis en curso cancelada.")

    def clear_queue(self) -> None:
        """Vacía la cola de pendientes."""
        if self._async_queue and self._loop:
            self._loop.call_soon_threadsafe(self._flush_async)
            logger.info("Cola vaciada.")

    def toggle(self) -> bool:
        self._enabled = not self._enabled
        logger.info("Voz %s.", "ACTIVADA" if self._enabled else "DESACTIVADA")
        return self._enabled

    def set_enabled(self, status: bool) -> None:
        self._enabled = status

    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def metrics(self) -> dict:
        """Retorna métricas de rendimiento + caché + memoria."""
        data = self._metrics.to_dict()
        data["cache"] = self._cache.stats()
        data["queue_size"] = self._async_queue.qsize() if self._async_queue else 0
        if self._proc and _HAS_PSUTIL:
            try:
                mem = self._proc.memory_info()
                data["memory_rss_mb"] = round(mem.rss / 1024 / 1024, 2)
                data["memory_vms_mb"] = round(mem.vms / 1024 / 1024, 2)
            except Exception:
                pass
        return data

    # ── Internals asyncio ──────────────────────────────────────────────────

    def _run_loop(self) -> None:
        """Punto de entrada del hilo: crea y ejecuta el event loop."""
        if _HAS_PYTHONCOM:
            try:
                pythoncom.CoInitialize()
            except Exception as exc:
                logger.warning("CoInitialize: %s", exc)

        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        self._async_queue = asyncio.PriorityQueue(maxsize=self._max_queue)
        self._stop_event = asyncio.Event()
        self._cancel_current = asyncio.Event()

        try:
            self._loop.run_until_complete(self._main())
        finally:
            self._loop.close()
            if _HAS_PYTHONCOM:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    async def _main(self) -> None:
        """Bucle principal asíncrono."""
        logger.debug("Event loop asyncio en marcha.")
        while self._running and not self._stop_event.is_set():
            try:
                item: _ProItem = await asyncio.wait_for(
                    self._async_queue.get(), timeout=0.5
                )
            except asyncio.TimeoutError:
                continue

            # Expiró antes de ser procesado
            if item.expired:
                self._metrics.total_expired += 1
                logger.warning("Expirado (TTL): %r", item.text)
                self._async_queue.task_done()
                continue

            # Cancelado externamente
            if item.cancel_event.is_set():
                logger.info("Cancelado: %r", item.text)
                self._async_queue.task_done()
                continue

            await self._process_item(item)
            self._async_queue.task_done()

        logger.debug("Bucle asyncio finalizado.")

    async def _enqueue_async(self, item: _ProItem) -> None:
        """Encola dentro del event loop."""
        try:
            self._async_queue.put_nowait((item.priority, item))
        except asyncio.QueueFull:
            logger.warning("Cola asyncio llena. Descartado: %r", item.text)

    def _flush_async(self) -> None:
        """Vacía la cola asyncio (llamar desde el event loop)."""
        while not self._async_queue.empty():
            try:
                self._async_queue.get_nowait()
                self._async_queue.task_done()
            except Exception:
                break

    async def _process_item(self, item: _ProItem) -> None:
        """Procesa un elemento: intenta edge-tts, luego pyttsx3."""
        self._cancel_current.clear()
        if self._on_speak:
            try:
                self._on_speak(item.text)
            except Exception:
                pass

        for attempt in range(1 + item.retries):
            if item.cancel_event.is_set() or self._cancel_current.is_set():
                logger.info("Pronunciación cancelada en intento %d.", attempt)
                return

            t0 = time.monotonic()
            ok = False

            if _HAS_EDGE_TTS:
                ok = await self._speak_edge(item.text)
            elif _HAS_PYTTSX3:
                ok = await asyncio.get_event_loop().run_in_executor(
                    None, functools.partial(self._speak_pyttsx3, item.text)
                )

            latency = time.monotonic() - t0

            if ok:
                self._metrics.total_spoken += 1
                self._metrics.record_latency(latency)
                logger.info(
                    "Pronunciado en %.3fs [intento=%d]: %r",
                    latency, attempt + 1, item.text,
                )
                return

            # Reintento con backoff
            self._metrics.total_errors += 1
            if attempt < item.retries:
                self._metrics.total_retried += 1
                wait = 0.3 * (2 ** attempt)
                logger.warning(
                    "Error al pronunciar. Reintento %d/%d en %.1fs...",
                    attempt + 1, item.retries, wait,
                )
                await asyncio.sleep(wait)

        logger.error("Fallo definitivo tras %d intentos: %r", 1 + item.retries, item.text)

    async def _speak_edge(self, text: str) -> bool:
        """Síntesis con Edge-TTS. Usa caché LRU para frases repetidas."""
        cached = self._cache.get(text)
        if cached:
            self._metrics.total_cached += 1
            logger.debug("Cache hit: %r", text)
            return await self._play_audio_bytes(cached)

        # Generar audio
        for voice_name in [self._voice] + EDGE_TTS_FALLBACK_VOICES:
            try:
                communicate = edge_tts.Communicate(
                    text,
                    voice=voice_name,
                    rate=self._edge_rate,
                )
                buf = io.BytesIO()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        buf.write(chunk["data"])
                audio_bytes = buf.getvalue()
                if audio_bytes:
                    self._cache.set(text, audio_bytes)
                    return await self._play_audio_bytes(audio_bytes)
            except Exception as exc:
                logger.warning("Edge-TTS [%s] error: %s", voice_name, exc)

        return False

    async def _play_audio_bytes(self, audio: bytes) -> bool:
        """Reproduce bytes de audio MP3 en un executor (no bloquea el loop)."""
        if _HAS_PYGAME:
            return await asyncio.get_event_loop().run_in_executor(
                None, functools.partial(self._play_pygame, audio)
            )
        # Fallback: guardar temporal y reproducir con sistema operativo
        return await asyncio.get_event_loop().run_in_executor(
            None, functools.partial(self._play_temp_file, audio)
        )

    def _play_pygame(self, audio: bytes) -> bool:
        """Reproduce audio MP3 usando pygame.mixer."""
        try:
            buf = io.BytesIO(audio)
            pygame.mixer.music.load(buf, "mp3")
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
            return True
        except Exception as exc:
            logger.error("pygame playback error: %s", exc)
            return False

    def _play_temp_file(self, audio: bytes) -> bool:
        """Reproduce audio MP3 guardando un archivo temporal."""
        import tempfile
        import subprocess
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                f.write(audio)
                tmp_path = f.name
            if os.name == "nt":
                os.startfile(tmp_path)
                time.sleep(3)  # estimado de reproducción
            else:
                subprocess.run(["mpg123", "-q", tmp_path], check=True)
            os.unlink(tmp_path)
            return True
        except Exception as exc:
            logger.error("Playback temp file error: %s", exc)
            return False

    def _speak_pyttsx3(self, text: str) -> bool:
        """Fallback síncrono con pyttsx3 (ejecutado en executor)."""
        if not _HAS_PYTTSX3:
            return False
        with self._pyttsx3_lock:
            try:
                if self._pyttsx3_engine is None:
                    self._pyttsx3_engine = pyttsx3.init()
                    self._pyttsx3_engine.setProperty("rate", self._pyttsx3_rate)
                    self._pyttsx3_engine.setProperty("volume", self._volume)
                self._pyttsx3_engine.say(text)
                self._pyttsx3_engine.runAndWait()
                return True
            except Exception as exc:
                logger.error("pyttsx3 fallback error: %s", exc)
                # Reiniciar motor
                try:
                    self._pyttsx3_engine.stop()
                except Exception:
                    pass
                self._pyttsx3_engine = None
                return False


# ── Singleton global ───────────────────────────────────────────────────────
_pro_instance: Optional[VoiceManagerPro] = None
_pro_lock = threading.Lock()


def get_voice_manager_pro(
    voice: str = EDGE_TTS_DEFAULT_VOICE,
    auto_start: bool = True,
) -> VoiceManagerPro:
    """Retorna la instancia singleton de VoiceManagerPro."""
    global _pro_instance
    with _pro_lock:
        if _pro_instance is None:
            _pro_instance = VoiceManagerPro(voice=voice)
            if auto_start:
                _pro_instance.start()
    return _pro_instance
