"""
Anti Gravity — Motor de Visión Centralizado v3.5
════════════════════════════════════════════════════════════════
Optimizaciones de Rendimiento y Arquitectura de Alta Velocidad:
- Captura multihilo dedicada con lectura en búfer atómico (Cero Espera I/O).
- Desacoplamiento de inferencia de IA y renderizado nativo:
  MediaPipe procesa copias reducidas (PROCESS_SCALE = 0.50) con interpolación cv2.INTER_NEAREST,
  mientras que el renderizado de gráficos y video corre en resolución fluida sin lag.
- Conversión de imagen optimizada hacia CustomTkinter con aceleración de redimensionado en C++.
- Medición y contador de FPS reales en tiempo real con filtrado suavizado.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.settings import BASE_DIR, FRAME_HEIGHT, FRAME_WIDTH, TARGET_FPS
from utils.camera import CameraCapture, abrir_camara_optimizada
from utils.drawing import (
    dibujar_caja_mano,
    dibujar_historial,
    dibujar_panel_superior,
    poner_letra,
    superponer_rectangulo_alfa,
)
from utils.tts_engine import get_tts_engine

logger = logging.getLogger(__name__)

FrameCallback = Callable[[np.ndarray], None]

DISPLAY_W = 960
DISPLAY_H = 540


# ── Utilidad de Alto Rendimiento para Conversión a CustomTkinter ───────────────

def fast_frame_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Conversión BGR -> RGB directa en memoria optimizada."""
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def frame_to_tk_image(frame_bgr: np.ndarray, target_w: int, target_h: int):
    """
    Convierte eficientemente un frame OpenCV BGR a PhotoImage para CustomTkinter/Tkinter.
    Utiliza cv2.resize en C++ para eliminar cuellos de botella de CPU respecto a PIL.
    """
    from PIL import Image, ImageTk

    fh, fw = frame_bgr.shape[:2]
    if fw != target_w or fh != target_h:
        redim = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    else:
        redim = frame_bgr
    rgb = cv2.cvtColor(redim, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


# ══════════════════════════════════════════════════════════════════════════════
#  INTERFAZ BASE: ModuleProcessor
# ══════════════════════════════════════════════════════════════════════════════

class ModuleProcessor(ABC):
    """
    Interfaz común para todos los módulos de procesamiento.

    Contrato:
      · process(frame, mp_results) -> frame BGR con HUD dibujado.
      · on_enter()  -> llamado ANTES de activar el módulo (estado limpio).
      · on_exit()   -> llamado AL DESACTIVAR el módulo (liberar recursos).
      · on_key(key) -> tecla enviada desde la GUI; True si fue consumida.
    """

    @abstractmethod
    def process(self, frame: np.ndarray, mp_results=None) -> np.ndarray:
        """Recibe frame BGR y landmarks pre-calculados; devuelve frame con HUD."""

    def on_enter(self) -> None:
        """Inicializa el estado del módulo. Llamado al activarlo."""

    def on_exit(self) -> None:
        """Libera recursos del módulo. Llamado al desactivarlo."""

    def on_key(self, key: int) -> bool:
        """Tecla presionada. True = consumida por este módulo."""
        return False

    def reset(self) -> None:
        """Alias de on_enter() para compatibilidad."""
        self.on_enter()


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESADOR 1: Abecedario (usa mp_results compartido)
# ══════════════════════════════════════════════════════════════════════════════

class AbecedarioProcessor(ModuleProcessor):
    """Reconocimiento de letras A-Z + Ñ. Usa mp_results del tracker compartido."""

    def __init__(self) -> None:
        from core.classifier import ClasificadorLetras, EstabilizadorLetra
        from core.hand_tracker import draw_hand_landmarks

        self._draw_landmarks = draw_hand_landmarks
        self._clasificador = ClasificadorLetras()
        self._estabilizador = EstabilizadorLetra(minimo_consecutivos=10)
        self._tts = get_tts_engine()
        self._ultima_letra = ""
        self._vacios = 0
        self._debug = False

    def on_enter(self) -> None:
        self._clasificador.reset()
        self._estabilizador.actualizar("")
        self._ultima_letra = ""
        self._vacios = 0
        logger.info("AbecedarioProcessor activado.")

    def on_exit(self) -> None:
        self._clasificador.reset()
        logger.info("AbecedarioProcessor desactivado.")

    def process(self, frame: np.ndarray, mp_results=None) -> np.ndarray:
        h, w = frame.shape[:2]
        letra = ""

        if mp_results and mp_results.multi_hand_landmarks:
            hl = mp_results.multi_hand_landmarks[0]
            self._draw_landmarks(frame, hl)
            dibujar_caja_mano(frame, hl, color=(0, 220, 100))
            detectada = self._clasificador.detectar(hl, w, h)
            letra = self._estabilizador.actualizar(detectada)
        else:
            self._clasificador.reset()
            self._estabilizador.actualizar("")

        # Anunciador TTS
        if letra:
            self._vacios = 0
            if letra != self._ultima_letra:
                self._ultima_letra = letra
                self._tts.speak(letra, cooldown=0.0, priority=True)
        else:
            self._vacios += 1
            if self._vacios >= 8:
                self._ultima_letra = ""

        dibujar_panel_superior(frame, "ABECEDARIO (A-Z + N)", self._tts.is_enabled(), 0)
        if letra:
            poner_letra(frame, letra, (45, 175), 4.5, (0, 0, 255), 7)

        superponer_rectangulo_alfa(frame, 0, h - 40, w, h, alpha=0.7)
        cv2.putText(
            frame,
            "V=Voz  D=Debug  ESC=Menu",
            (16, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        return frame

    def on_key(self, key: int) -> bool:
        if key in (ord("v"), ord("V")):
            self._tts.toggle()
            return True
        if key in (ord("d"), ord("D")):
            self._debug = not self._debug
            return True
        return False


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESADOR 2: Palabras / Gestos (usa mp_results compartido)
# ══════════════════════════════════════════════════════════════════════════════

class PalabrasProcessor(ModuleProcessor):
    """Reconocimiento bimanual de palabras y gestos compuestos."""

    _COLOR_MANO = {"Left": (255, 180, 0), "Right": (0, 180, 255)}

    def __init__(self) -> None:
        from core.hand_tracker import draw_hand_landmarks
        from core.word_recognizer import ReconocedorPalabras

        self._draw_landmarks = draw_hand_landmarks
        self._reconocedor = ReconocedorPalabras()
        self._tts = get_tts_engine()
        self._historial: Deque[str] = deque(maxlen=8)
        self._sena_actual = ""
        self._confianza = 0.0

    def on_enter(self) -> None:
        self._historial.clear()
        self._sena_actual = ""
        self._confianza = 0.0
        self._reconocedor.reset()
        logger.info("PalabrasProcessor activado.")

    def on_exit(self) -> None:
        self._reconocedor.reset()
        logger.info("PalabrasProcessor desactivado.")

    def _agrupar_manos(self, mp_results) -> Dict:
        manos: Dict = {}
        for i, hl in enumerate(mp_results.multi_hand_landmarks or []):
            ets = mp_results.multi_handedness or []
            et = ets[i].classification[0].label if i < len(ets) else "Right"
            if et in manos:
                et = "Left" if et == "Right" else "Right"
            manos[et] = hl
        return manos

    def process(self, frame: np.ndarray, mp_results=None) -> np.ndarray:
        h, w = frame.shape[:2]
        manos = self._agrupar_manos(mp_results) if mp_results else {}

        for et, hl in manos.items():
            self._draw_landmarks(frame, hl)
            dibujar_caja_mano(frame, hl, color=self._COLOR_MANO.get(et, (0, 180, 255)))

        resultado = self._reconocedor.procesar(manos, w, h) if manos else None
        if resultado is None:
            self._reconocedor.procesar({}, w, h)
        else:
            if len(manos) == 2:
                pts = [
                    (int(hl.landmark[9].x * w), int(hl.landmark[9].y * h))
                    for hl in manos.values()
                ]
                cv2.line(frame, pts[0], pts[1], (255, 255, 255), 1, cv2.LINE_AA)
            if resultado.nuevo and resultado.texto:
                self._sena_actual = resultado.nombre + ("  [2 manos]" if resultado.compuesto else "")
                self._confianza = resultado.confianza
                self._historial.appendleft(f"{time.strftime('%H:%M:%S')}  {resultado.texto}")
                self._tts.speak(resultado.texto, cooldown=0.0, priority=True)

        dibujar_panel_superior(frame, "MODO PALABRAS Y GESTOS (2 MANOS)", self._tts.is_enabled(), 0)
        if self._sena_actual:
            cv2.putText(
                frame,
                f"Sena: {self._sena_actual}",
                (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Confianza: {int(self._confianza * 100)}%",
                (20, 148),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 220, 100),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "Esperando sena...",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (160, 160, 170),
                1,
                cv2.LINE_AA,
            )

        dibujar_historial(frame, self._historial)
        return frame

    def on_key(self, key: int) -> bool:
        if key in (ord("v"), ord("V")):
            self._tts.toggle()
            return True
        if key in (ord("c"), ord("C")):
            self._historial.clear()
            self._sena_actual = ""
            self._reconocedor.reset()
            return True
        return False


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESADOR 3: Pizarra Interactiva (Geometría, Vectores, Ángulos y Dibujo)
# ══════════════════════════════════════════════════════════════════════════════

class PizarraProcessor(ModuleProcessor):
    """
    Pizarra Interactiva — v3.5
    Incluye:
      • Visualización de vectores en tiempo real con flechas direccionales (cv2.arrowedLine),
        componentes (dx, dy) y magnitud.
      • Cálculo y renderizado de ángulos internos en vértices con arcos y grados (°).
      • HUD de dimensiones flotante con etiquetas semitransparentes (lados, perímetro, área).
      • Trazo fino estilizado (2-4 px) con antialiasing e interpolación continua.
      • Puntero con círculo indicador de grosor y longitud acumulada del trazo.
      • Exportación dual PNG a capturas_pizarra/ con notificación flotante no bloqueante.
    """

    def __init__(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        from core.whiteboard import (
            BASE_DIR,
            BRUSH_MAX,
            BRUSH_MIN,
            BRUSH_STEP_KEY,
            MODEL_PATH,
            MODEL_URL,
            WINDOW_H,
            WINDOW_W,
            ModeloCamara,
            RelojVideo,
            WhiteboardMode,
            WhiteboardState,
            compose_image,
            detectar_manos,
            draw_figura_preview,
            draw_hud,
            draw_pizarra_cursor,
            ensure_model,
            extraer_manos_mp,
            save_canvas,
            update_state,
        )

        try:
            ensure_model(MODEL_URL, MODEL_PATH)
            try:
                base_opts = mp_python.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes())
            except Exception:
                base_opts = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))

            options = vision.HandLandmarkerOptions(
                base_options=base_opts,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.75,
                min_hand_presence_confidence=0.75,
                min_tracking_confidence=0.75,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            logger.warning("HandLandmarker tasks fallback to shared tracker: %s", exc)
            self._detector = None

        self._WS = WhiteboardState
        self._WM = WhiteboardMode
        self._MC = ModeloCamara
        self._RV = RelojVideo
        self._detectar = detectar_manos
        self._extraer_mp = extraer_manos_mp
        self._update = update_state
        self._compose = compose_image
        self._draw_fig = draw_figura_preview
        self._draw_hud = draw_hud
        self._draw_cursor = draw_pizarra_cursor
        self._save = save_canvas
        self._BASE_DIR = BASE_DIR
        self._BMIN, self._BMAX, self._BSTEP = BRUSH_MIN, BRUSH_MAX, BRUSH_STEP_KEY
        self.WW, self.WH = DISPLAY_W, DISPLAY_H

        self._show_hud = True
        self._show_help = True
        self._state = None
        self._cam_model = None
        self._reloj = None
        self._fps = 0.0
        self._t_prev = time.time()
        self._t_ultimo_trazo = 0.0
        self._aviso = ""
        self._t_aviso = 0.0
        self._last_out = None

        # Inicialización inmediata de estado
        self._init_state()

    def _init_state(self) -> None:
        self._state = self._WS(self.WW, self.WH)
        self._state.modo = self._WM.DIBUJO
        self._cam_model = self._MC(self.WW, self.WH)
        self._reloj = self._RV()
        self._fps = 0.0
        self._t_prev = time.monotonic()

    def on_enter(self) -> None:
        self._init_state()
        self._show_hud = True
        self._show_help = True
        logger.info("PizarraProcessor activado (Modo: Dibujo Libre).")

    def on_exit(self) -> None:
        logger.info("PizarraProcessor desactivado.")

    def process(self, frame: np.ndarray, mp_results=None) -> np.ndarray:
        if frame.shape[1] != self.WW or frame.shape[0] != self.WH:
            frame = cv2.resize(frame, (self.WW, self.WH))

        # 1. Extraer manos desde mp_results pre-calculado por VisionEngine
        if mp_results is not None:
            manos = self._extraer_mp(mp_results, self.WW, self.WH)
        elif self._detector is not None and self._reloj is not None:
            manos = self._detectar(frame, self._detector, self._reloj)
        else:
            manos = []

        # 2. Actualizar máquina de estados y componer canvas
        self._update(self._state, manos, self._cam_model)
        out = self._compose(frame, self._state)

        # 3. Preview de figura activa con vectores y arcos angulares
        if self._state.modo is self._WM.FIGURA and self._state.fig_activa and self._state.fig_actual:
            self._draw_fig(out, self._state.fig_actual, self._state.get_color())

        # 4. Cursores dinámicos, retículos, longitud acumulada y esqueleto
        self._draw_cursor(out, manos, self._state)
        self._last_out = out.copy()

        # 5. FPS suavizados y notificación de guardado
        ahora = time.time()
        dt = max(ahora - self._t_prev, 1e-6)
        fps_inst = 1.0 / dt
        self._fps = (0.9 * self._fps + 0.1 * fps_inst) if self._fps > 0.0 else fps_inst
        self._t_prev = ahora

        if self._aviso and time.time() - self._t_aviso > 3.5:
            self._aviso = ""

        dibujando_activo = (
            self._state.current.mode in ("DRAWING", "ERASING", "FIGURE")
            or self._state.fig_activa
        )
        if dibujando_activo:
            self._t_ultimo_trazo = time.time()

        ocultar_por_dibujo = dibujando_activo or (time.time() - self._t_ultimo_trazo < 0.6)
        if self._show_hud and not ocultar_por_dibujo:
            self._draw_hud(out, self._state, self._fps, self._show_help, self._aviso)

        return out

    # ── API para Controles de GUI ─────────────────────────────────────────────

    def set_modo_dibujo(self) -> None:
        if self._state:
            self._state.set_modo(self._WM.DIBUJO)

    def set_modo_figura(self) -> None:
        if self._state:
            self._state.set_modo(self._WM.FIGURA)

    def set_color(self, idx: int) -> None:
        if self._state:
            self._state.set_color(idx)

    def aumentar_pincel(self) -> int:
        if self._state:
            return self._state.cambiar_grosor(self._BSTEP)
        return 3

    def reducir_pincel(self) -> int:
        if self._state:
            return self._state.cambiar_grosor(-self._BSTEP)
        return 3

    def limpiar(self) -> None:
        if self._state:
            self._state.clear()

    def deshacer(self) -> None:
        if self._state:
            self._state.undo_last()

    def guardar(self) -> str:
        """Exporta en doble modalidad (completa + lienzo limpio) a capturas_pizarra/."""
        if self._state:
            full = getattr(self, "_last_out", None)
            nombre_l, nombre_c = self._save(self._state.canvas, self._BASE_DIR, full)
            self._aviso = f"¡Captura guardada con éxito! ({nombre_c})"
            self._t_aviso = time.time()
            return f"{nombre_l}, {nombre_c}"
        return ""

    def siguiente_figura(self) -> str:
        if self._state:
            self._state.figura = self._state.figura.siguiente()
            return self._state.figura.value
        return ""

    def get_state(self) -> Optional[object]:
        return self._state

    def on_key(self, key: int) -> bool:
        if self._state is None:
            return False
        s = self._state
        m = {
            9: lambda: setattr(self, "_show_hud", not self._show_hud),
            ord("h"): lambda: setattr(self, "_show_help", not self._show_help),
            ord("H"): lambda: setattr(self, "_show_help", not self._show_help),
            ord("m"): lambda: s.cambiar_modo(),
            ord("M"): lambda: s.cambiar_modo(),
            ord("c"): lambda: s.clear(),
            ord("C"): lambda: s.clear(),
            ord("u"): lambda: s.undo_last(),
            ord("U"): lambda: s.undo_last(),
            ord("s"): lambda: self.guardar(),
            ord("S"): lambda: self.guardar(),
            ord("g"): lambda: setattr(s, "figura", s.figura.siguiente()),
            ord("G"): lambda: setattr(s, "figura", s.figura.siguiente()),
            ord("f"): lambda: setattr(s, "auto_fijar", not s.auto_fijar),
            ord("F"): lambda: setattr(s, "auto_fijar", not s.auto_fijar),
            ord("+"): lambda: self.aumentar_pincel(),
            ord("]"): lambda: self.aumentar_pincel(),
            ord("-"): lambda: self.reducir_pincel(),
            ord("["): lambda: self.reducir_pincel(),
            ord(","): lambda: s.cambiar_borrador(-4),
            ord("."): lambda: s.cambiar_borrador(4),
        }
        for k in range(ord("1"), ord("6")):
            m[k] = lambda v=k: s.set_color(v - ord("1"))
        if key in m:
            m[key]()
            return True
        return False


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESADOR 4: Filtros AR
# ══════════════════════════════════════════════════════════════════════════════

class FiltrosARProcessor(ModuleProcessor):
    """Procesador de filtros de Realidad Aumentada."""

    def __init__(self) -> None:
        from core.ar_filters import FiltrosARProcessor as _AR

        self._impl = _AR()

    @property
    def _nombre(self) -> str:
        return getattr(self._impl, "_nombre", "Filtro AR")

    @property
    def nombre(self) -> str:
        return getattr(self._impl, "nombre", "Filtro AR")

    def on_enter(self) -> None:
        self._impl.on_enter()

    def on_exit(self) -> None:
        self._impl.on_exit()

    def process(self, frame: np.ndarray, mp_results=None) -> np.ndarray:
        return self._impl.process(frame, mp_results)

    def on_key(self, key: int) -> bool:
        return self._impl.on_key(key)


# ══════════════════════════════════════════════════════════════════════════════
#  ADAPTADOR DE JUEGOS (GameAdapter)
# ══════════════════════════════════════════════════════════════════════════════

class GameAdapter(ModuleProcessor):
    """Adapta minijuegos interactivos al bucle continuo de VisionEngine."""

    def __init__(self, game_factory: Callable) -> None:
        self._factory = game_factory
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._finished = False
        self._game_obj = None

    def on_enter(self) -> None:
        self._finished = False
        self._running = True
        self._game_obj = self._factory()
        self._thread = threading.Thread(
            target=self._run_game, daemon=True, name="GameAdapter-Thread"
        )
        self._thread.start()
        logger.info("GameAdapter: juego iniciado.")

    def on_exit(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._game_obj = None
        logger.info("GameAdapter: juego detenido.")

    def _run_game(self) -> None:
        try:
            if self._game_obj:
                self._game_obj.jugar(parent_window=None)
        except Exception as exc:
            logger.error("Error en juego: %s", exc)
        finally:
            self._finished = True
            self._running = False

    def process(self, frame: np.ndarray, mp_results=None) -> np.ndarray:
        out = frame.copy()
        superponer_rectangulo_alfa(out, 0, 0, out.shape[1], out.shape[0], alpha=0.7)
        msg = "Juego en curso..." if not self._finished else "Partida terminada."
        cv2.putText(
            out,
            f"  {msg}",
            (60, out.shape[0] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 215, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            "Regresa al Dashboard para continuar.",
            (60, out.shape[0] // 2 + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        return out

    @property
    def terminado(self) -> bool:
        return self._finished


# ══════════════════════════════════════════════════════════════════════════════
#  MOTOR DE VISIÓN CENTRALIZADO v3.5
# ══════════════════════════════════════════════════════════════════════════════

class VisionEngine:
    """
    Motor centralizado de captura asíncrona e inferencia desacoplada.
    Flujo por fotograma:
      1. CameraCapture.read() -> Frame nativo instantáneo (cero espera I/O).
      2. HandTracker.process(frame) -> Inferencia en downscale (cv2.INTER_NEAREST)
         con suavizado adaptativo dinámico in-place.
      3. ModuleProcessor.process(frame, mp_results) -> Renderizado en resolución nativa.
      4. frame_callback(frame_procesado) -> Entrega a CustomTkinter.
    """

    def __init__(self, source) -> None:
        self._source = source
        self._cam: Optional[CameraCapture] = None
        self._tracker: Optional[object] = None
        self._processor: Optional[ModuleProcessor] = None
        self._frame_callback: Optional[FrameCallback] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Métricas de FPS del motor
        self._fps = 0.0
        self._t_prev_fps = time.time()

    def start(self) -> bool:
        """Abre cámara optimizada y arranca el hilo central de procesamiento."""
        from core.hand_tracker import HandTracker

        self._cam = abrir_camara_optimizada(source=self._source, threaded=True)
        if self._cam is None:
            logger.error("VisionEngine: no se pudo abrir la cámara.")
            return False

        # Instancia única compartida de MediaPipe con inferencia desacoplada
        self._tracker = HandTracker(max_num_hands=2)
        logger.info("VisionEngine: HandTracker compartido inicializado.")

        self._running = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="VisionEngine-Worker"
        )
        self._thread.start()
        logger.info("VisionEngine iniciado a máxima velocidad. Fuente: %s", self._source)
        return True

    def stop(self) -> None:
        """Detiene el hilo worker, libera el tracker y la cámara."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._tracker:
            try:
                self._tracker.close()
            except Exception:
                pass
            self._tracker = None
        if self._cam:
            self._cam.release()
            self._cam = None
        logger.info("VisionEngine detenido.")

    def set_processor(self, processor: Optional[ModuleProcessor]) -> None:
        """Cambia el módulo activo de forma atómica y thread-safe."""
        with self._lock:
            old = self._processor
            if old is not None:
                try:
                    old.on_exit()
                except Exception as exc:
                    logger.warning("Error en on_exit() de %s: %s", type(old).__name__, exc)
            if processor is not None:
                try:
                    processor.on_enter()
                except Exception as exc:
                    logger.warning("Error en on_enter() de %s: %s", type(processor).__name__, exc)
            self._processor = processor

    def set_frame_callback(self, cb: Optional[FrameCallback]) -> None:
        self._frame_callback = cb

    def send_key(self, key: int) -> bool:
        with self._lock:
            proc = self._processor
        if proc is not None:
            return proc.on_key(key)
        return False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def fps(self) -> float:
        return self._fps

    def _loop(self) -> None:
        """Bucle continuo de alta velocidad de captura y despacho."""
        while self._running:
            if self._cam is None:
                time.sleep(0.01)
                continue

            ok, frame = self._cam.read()
            if not ok or frame is None:
                time.sleep(0.001)
                continue

            # Ajuste a resolución estándar
            if frame.shape[1] != DISPLAY_W or frame.shape[0] != DISPLAY_H:
                frame = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))

            # 1. Inferencia compartida de MediaPipe con copia reducida interna
            mp_results = None
            if self._tracker is not None:
                try:
                    mp_results = self._tracker.process(frame)
                except Exception as exc:
                    logger.warning("Error en HandTracker: %s", exc)

            with self._lock:
                proc = self._processor

            # 2. Procesamiento del módulo activo
            if proc is not None:
                try:
                    out = proc.process(frame.copy(), mp_results)
                except Exception as exc:
                    logger.warning("Error en procesador %s: %s", type(proc).__name__, exc)
                    out = self._frame_idle(frame)
            else:
                out = self._frame_idle(frame)

            # 3. Métrica de FPS reales suavizados usando time.time()
            ahora = time.time()
            dt = max(ahora - self._t_prev_fps, 1e-6)
            fps_inst = 1.0 / dt
            self._fps = (
                0.90 * self._fps + 0.10 * fps_inst if self._fps > 0.0 else fps_inst
            )
            self._t_prev_fps = ahora

            # Dibujar contador de FPS directamente sobre el fotograma OpenCV (sin tocar la GUI)
            cv2.putText(
                out,
                f"FPS: {self._fps:.1f}",
                (max(10, out.shape[1] - 145), 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 255, 128),
                2,
                cv2.LINE_AA,
            )

            # 4. Entrega asíncrona a la interfaz gráfica
            cb = self._frame_callback
            if cb is not None:
                try:
                    cb(out)
                except Exception as exc:
                    logger.debug("Error en frame_callback: %s", exc)

    def _frame_idle(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        superponer_rectangulo_alfa(out, 0, 0, DISPLAY_W, 54, alpha=0.88)
        cv2.putText(
            out,
            "Anti Gravity  —  Selecciona un modulo en el panel lateral",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )
        return out
