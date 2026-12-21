"""
Pizarra Virtual Interactiva — v2.5 (Motor Matemático & AR Vision)
═════════════════════════════════════════════════════════════════

MODOS DE INTERFAZ
─────────────────
  MODO 1 – FIGURAS GEOMÉTRICAS Y VECTORES 3D (tecla M o botón HUD)
      • Unión de dos índices para definir figuras en tiempo real.
      • Representación de vectores con flechas direccionales (cv2.arrowedLine),
        mostrando componentes (dx, dy) y magnitud métrica/píxel.
      • Detección y renderizado de ángulos internos en arcos con valores en grados (°).
      • HUD geométrico flotante semitransparente con perímetro, área y dimensiones.

  MODO 2 – DIBUJO LIBRE CONTINUO (tecla M o botón HUD)
      • Trazo fino y estilizado (2-4 px) anti-aliasing con cv2.LINE_AA.
      • Interpolación continua entre fotogramas para eliminar saltos a alta velocidad.
      • Control dinámico de grosor e indicador de radio y longitud de trazo acumulada.
      • Mano izquierda: gesto pinch pulgar-índice para control gestual del grosor.

EXPORTACIÓN Y CAPTURA
─────────────────────
  Doble modalidad de guardado en la carpeta local capturas_pizarra/:
    1. Fotograma completo: video + anotaciones + vectores + HUD.
    2. Lienzo limpio: trazos y figuras sobre fondo oscuro elegante.
  Confirmación visual inmediata en el HUD sin congelar el hilo de video.
"""

from __future__ import annotations

import logging
import os
import time
import math
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Any, Deque, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from core.geometry3d import (
    Figura2D,
    MedidasFigura,
    ModeloCamara,
    SuavizadorEMA,
    TipoFigura,
    calcular_figura,
    construir_figura_2d,
    escala_mano,
    punto_3d,
)

logger = logging.getLogger("whiteboard")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

ColorTuple = Tuple[int, int, int]
Point2D = Tuple[int, int]

# ── Constantes y Configuración ────────────────────────────────────────────────
WINDOW_W, WINDOW_H = 960, 540
DETECT_W = 360

SMOOTH_FACTOR = 0.38
CAM_CONTRAST, CAM_BRIGHTNESS = 0.85, -6
BLEND_FRAME_WEIGHT, BLEND_CANVAS_WEIGHT = 0.30, 0.85

EXT_RATIO = 1.60
FIG_CONFIRM_FRAMES = 4
FIG_RELEASE_FRAMES = 8
FIG_MIN_PX = 25
SMOOTH_3D = 0.40
UNDO_MAX = 8

# Pincel fino y estilizado por defecto
BRUSH_MIN = 2
BRUSH_MAX = 24
BRUSH_DEFAULT = 3
BRUSH_STEP_KEY = 1

PINCH_PX_MIN = 20
PINCH_PX_MAX = 180

PALETTE: List[Tuple[str, ColorTuple]] = [
    ("Cyan AR",   (255, 215,   0)),   # BGR
    ("Verde",     ( 60, 220, 100)),
    ("Rojo",      ( 40,  40, 230)),
    ("Amarillo",  ( 20, 220, 240)),
    ("Blanco",    (245, 245, 245)),
    ("Violeta",   (240,  80, 160)),
]

BASE_DIR    = Path(__file__).resolve().parent.parent
MODEL_PATH  = BASE_DIR / "hand_landmarker.task"
MODEL_URL   = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
WINDOW_NAME = "Anti Gravity - Pizarra Virtual 3D"


# ── Máquina de estados: Modos ──────────────────────────────────────────────────
class WhiteboardMode(Enum):
    """Modos de interfaz de la Pizarra Virtual."""
    FIGURA = auto()   # MODO 1: vectores y figuras geométricas 3D
    DIBUJO = auto()   # MODO 2: trazo libre e interpolación fluida

    def siguiente(self) -> "WhiteboardMode":
        orden = list(WhiteboardMode)
        return orden[(orden.index(self) + 1) % len(orden)]

    def label(self) -> str:
        return {
            WhiteboardMode.FIGURA: "MODO 1 - FIGURAS Y VECTORES 3D",
            WhiteboardMode.DIBUJO: "MODO 2 - DIBUJO LIBRE CONTINUO",
        }[self]

    def color_hud(self) -> ColorTuple:
        return {
            WhiteboardMode.FIGURA: (0,   215, 255),
            WhiteboardMode.DIBUJO: (60,  220, 100),
        }[self]


# ── Estructuras de datos ───────────────────────────────────────────────────────
@dataclass
class HandState:
    mode: str          # IDLE | DRAWING | HOVER | ERASING | FIGURE
    hand_id: int = 0
    idx_up: bool = False
    mid_up: bool = False
    apuntando: bool = False


def get_empty_state() -> HandState:
    return HandState(mode="IDLE")


@dataclass
class ManoPizarra:
    landmarks: Any
    puntos: List[Point2D]
    estado: HandState
    handedness: str = "Right"


@dataclass
class FiguraViva:
    figura2d: Figura2D
    medidas: MedidasFigura
    a_px: np.ndarray
    b_px: np.ndarray


class WhiteboardState:
    """Centraliza el estado mutable de la pizarra y el trazo."""

    def __init__(self, w: int, h: int) -> None:
        self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
        self.dirty = False

        # Trazo estilizado fino
        self.brush_size = BRUSH_DEFAULT
        self.eraser_size = 38
        self.color_idx = 0
        self.prev_point: Optional[np.ndarray] = None
        self.modo_previo_draw = "IDLE"
        self.stroke_length: float = 0.0

        # Historial para deshacer
        self.undo: Deque[np.ndarray] = deque(maxlen=UNDO_MAX)

        # Estado del gesto activo
        self.current = get_empty_state()
        self.modo: WhiteboardMode = WhiteboardMode.DIBUJO

        # Estado de figuras geométricas y vectores
        self.figura = TipoFigura.CUADRADO
        self.auto_fijar = True
        self.fig_on = 0
        self.fig_off = 0
        self.fig_activa = False
        self.fig_actual: Optional[FiguraViva] = None
        self.suavizador = SuavizadorEMA(SMOOTH_3D)

        # Control gestual de grosor (pinch mano izquierda)
        self.pinch_brush_override: Optional[int] = None

        # Notificación de guardado en HUD
        self.aviso_captura = ""
        self.t_aviso_captura = 0.0

    def get_color(self) -> ColorTuple:
        return PALETTE[self.color_idx][1]

    def effective_brush(self) -> int:
        return self.pinch_brush_override if self.pinch_brush_override is not None else self.brush_size

    def push_undo(self) -> None:
        self.undo.append(self.canvas.copy())

    def undo_last(self) -> None:
        if self.undo:
            self.canvas = self.undo.pop()
            self.dirty = True

    def clear(self) -> None:
        if self.dirty:
            self.push_undo()
        self.canvas[:] = 0
        self.dirty = False
        self.stroke_length = 0.0

    def set_modo(self, modo: WhiteboardMode) -> None:
        if self.modo == modo:
            return
        self.modo = modo
        self.prev_point = None
        self.modo_previo_draw = "IDLE"
        self.stroke_length = 0.0
        if self.modo is not WhiteboardMode.FIGURA and self.fig_activa:
            if self.auto_fijar:
                _fijar_figura(self)
            self.fig_activa = False
            self.fig_actual = None
            self.suavizador.reset()
        self.fig_on = 0
        self.fig_off = 0

    def set_color(self, idx: int) -> None:
        if 0 <= idx < len(PALETTE):
            self.color_idx = idx

    def cambiar_grosor(self, delta: int) -> int:
        self.brush_size = int(np.clip(self.brush_size + delta, BRUSH_MIN, BRUSH_MAX))
        return self.brush_size

    def cambiar_borrador(self, delta: int) -> int:
        self.eraser_size = int(np.clip(self.eraser_size + delta, 12, 100))
        return self.eraser_size

    def cambiar_modo(self) -> None:
        self.set_modo(self.modo.siguiente())


# ── Utilidades Geométricas y de Video ──────────────────────────────────────────
class RelojVideo:
    def __init__(self) -> None:
        self._ultimo = 0

    def siguiente_ms(self) -> int:
        ts = int(time.monotonic() * 1000)
        self._ultimo = ts if ts > self._ultimo else self._ultimo + 1
        return self._ultimo


def get_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def smooth_cursor(prev: Optional[np.ndarray], target: Point2D, factor: float) -> np.ndarray:
    tgt = np.array(target, dtype=np.float32)
    return tgt if prev is None else prev * (1.0 - factor) + tgt * factor


def extract_pixel_coords(hand_landmarks: Any, width: int, height: int) -> List[Point2D]:
    return [
        (int(np.clip(lm.x * width, 0, width - 1)),
         int(np.clip(lm.y * height, 0, height - 1)))
        for lm in hand_landmarks
    ]


# ── Exportación y Guardado Inteligente en capturas_pizarra/ ────────────────────
def save_canvas(
    canvas: np.ndarray,
    base_dir: Path,
    full_frame: Optional[np.ndarray] = None
) -> Tuple[str, str]:
    """
    Guarda el trabajo de la pizarra en doble modalidad dentro de capturas_pizarra/:
      1. Fotograma completo: video de cámara con trazos, vectores, ángulos y HUD.
      2. Lienzo limpio: trazos y gráficos sobre fondo oscuro (#121214).
    Retorna los nombres de los dos archivos guardados.
    """
    out_dir = base_dir / "capturas_pizarra"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Lienzo limpio sobre fondo oscuro elegante
    h, w = canvas.shape[:2]
    fondo_oscuro = np.full_like(canvas, (20, 18, 18), dtype=np.uint8)
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)[1] > 0

    lienzo_limpio = fondo_oscuro.copy()
    lienzo_limpio[mask] = canvas[mask]

    nombre_lienzo = f"pizarra_lienzo_{ts}.png"
    ruta_lienzo = out_dir / nombre_lienzo
    cv2.imwrite(str(ruta_lienzo), lienzo_limpio)

    # 2. Fotograma completo con video + HUD
    nombre_completa = f"pizarra_completa_{ts}.png"
    ruta_completa = out_dir / nombre_completa
    frame_guardar = full_frame if full_frame is not None else lienzo_limpio
    cv2.imwrite(str(ruta_completa), frame_guardar)

    logger.info("Capturas guardadas en: %s", out_dir)
    return nombre_lienzo, nombre_completa


def ensure_model(model_url: str, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 1024:
        return
    try:
        urllib.request.urlretrieve(model_url, output_path)
    except Exception as exc:
        logger.error("No se pudo descargar el modelo MediaPipe: %s", exc)
        raise


def create_detector(model_path: Path) -> vision.HandLandmarker:
    try:
        model_bytes = model_path.read_bytes()
        base_opts = python.BaseOptions(model_asset_buffer=model_bytes)
    except Exception:
        base_opts = python.BaseOptions(model_asset_path=str(model_path))

    options = vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.65,
    )
    return vision.HandLandmarker.create_from_options(options)


# ── Clasificación de Gestos Normalizada (Invariante a Escala) ──────────────────
def classify_gesture(points: List[Point2D]) -> HandState:
    """
    Clasifica el gesto de una mano normalizado según el tamaño de la palma.
    Invariante a la distancia cámara-mano usando la distancia landmark 0 (muñeca)
    a landmark 9 (base dedo medio) como referencia métrica unitaria.
    """
    if not points or len(points) < 21:
        return get_empty_state()

    def d(i: int, j: int) -> float:
        return get_distance(points[i], points[j])

    # Unidad de referencia: tamaño de la palma
    d_palma = max(d(0, 9), 12.0)

    def d_norm(i: int, j: int) -> float:
        return d(i, j) / d_palma

    def dedo_extendido(punta: int, pip: int, mcp: int) -> bool:
        norm_punta = d_norm(0, punta)
        norm_pip   = d_norm(0, pip)
        norm_mcp   = d_norm(0, mcp)

        # Ángulo en la articulación PIP (invariante a rotación de la mano)
        v1 = (points[mcp][0] - points[pip][0], points[mcp][1] - points[pip][1])
        v2 = (points[punta][0] - points[pip][0], points[punta][1] - points[pip][1])
        n1 = max(math.hypot(v1[0], v1[1]), 1e-4)
        n2 = max(math.hypot(v2[0], v2[1]), 1e-4)
        cos_ang = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
        recto = cos_ang < -0.65  # ángulo > ~130°

        # Condición 1: distancia normalizada mayor que articulaciones intermedias
        if norm_punta > norm_pip * 1.08 and norm_punta > norm_mcp * 1.15 and norm_punta > 1.12:
            return True
        # Condición 2: dedo recto y extendido desde su nudillo (invariante a inclinación)
        if recto and d_norm(mcp, punta) > 0.55 and norm_punta > norm_mcp * 1.05:
            return True
        return False

    idx = dedo_extendido(8, 6, 5)     # Índice
    mid = dedo_extendido(12, 10, 9)   # Medio
    ani = dedo_extendido(16, 14, 13)  # Anular
    men = dedo_extendido(20, 18, 17)  # Meñique

    n_ext = sum([idx, mid, ani, men])

    if n_ext >= 3:
        mode = "ERASING"
    elif idx and mid and not ani:
        mode = "HOVER"       # Lápiz levantado: mueve cursor sin rayar
    elif idx and not mid:
        mode = "DRAWING"     # Solo índice levantado: dibujar
    elif idx:
        mode = "DRAWING"
    else:
        mode = "IDLE"

    apuntando = idx and not (mid or ani or men)
    return HandState(mode=mode, hand_id=1, idx_up=idx, mid_up=mid, apuntando=apuntando)


def extraer_manos_mp(mp_results: Any, w: int, h: int) -> List[ManoPizarra]:
    """Extrae manos desde mp_results compatible con Solutions y Tasks."""
    if not mp_results:
        return []

    manos: List[ManoPizarra] = []

    # MediaPipe Solutions
    if hasattr(mp_results, "multi_hand_landmarks") and mp_results.multi_hand_landmarks:
        handedness_list = getattr(mp_results, "multi_handedness", None) or []
        for i, hl in enumerate(mp_results.multi_hand_landmarks):
            lm_list = hl.landmark
            puntos = [
                (int(np.clip(lm.x * w, 0, w - 1)),
                 int(np.clip(lm.y * h, 0, h - 1)))
                for lm in lm_list
            ]
            estado = classify_gesture(puntos)
            hand_label = "Right"
            if i < len(handedness_list) and handedness_list[i].classification:
                hand_label = handedness_list[i].classification[0].label
            manos.append(ManoPizarra(lm_list, puntos, estado, handedness=hand_label))
        return manos

    # MediaPipe Tasks
    if hasattr(mp_results, "hand_landmarks") and mp_results.hand_landmarks:
        handedness_list = getattr(mp_results, "handedness", None) or []
        for i, lms in enumerate(mp_results.hand_landmarks):
            puntos = extract_pixel_coords(lms, w, h)
            estado = classify_gesture(puntos)
            hand_label = "Right"
            if i < len(handedness_list) and handedness_list[i]:
                hand_label = handedness_list[i][0].display_name
            manos.append(ManoPizarra(lms, puntos, estado, handedness=hand_label))
        return manos

    return []


def dibujar_esqueleto_mano(img: np.ndarray, puntos: List[Point2D]) -> None:
    conexiones = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12),
        (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]
    for i, j in conexiones:
        if i < len(puntos) and j < len(puntos):
            cv2.line(img, puntos[i], puntos[j], (65, 65, 75), 1, cv2.LINE_AA)
    for p in puntos:
        cv2.circle(img, p, 2, (100, 100, 120), -1, cv2.LINE_AA)


def detectar_manos(
    frame: np.ndarray,
    detector: vision.HandLandmarker,
    reloj: RelojVideo,
) -> List[ManoPizarra]:
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = detector.detect_for_video(mp_img, reloj.siguiente_ms())
    return extraer_manos_mp(results, w, h)


# ── Medición y Fijación de Figuras ─────────────────────────────────────────────
def _medir_figura(
    state: WhiteboardState,
    manos: List[ManoPizarra],
    cam: ModeloCamara,
) -> Optional[FiguraViva]:
    if len(manos) < 2:
        return None

    izq = next((m for m in manos if m.handedness == "Left"), None)
    der = next((m for m in manos if m.handedness == "Right"), None)
    if izq is None or der is None or izq is der:
        ordenadas = sorted(manos[:2], key=lambda m: m.puntos[8][0])
        izq, der = ordenadas[0], ordenadas[1]

    if len(izq.landmarks) < 21 or len(der.landmarks) < 21:
        return None

    pt_a = np.array(izq.puntos[8], dtype=np.float32)
    pt_b = np.array(der.puntos[8], dtype=np.float32)

    if float(np.linalg.norm(pt_b - pt_a)) < FIG_MIN_PX:
        return None

    suav = state.suavizador(np.hstack([pt_a, pt_b]))
    pt_a_s, pt_b_s = suav[:2], suav[2:]

    escala_a = escala_mano(izq.landmarks, cam)
    escala_b = escala_mano(der.landmarks, cam)
    p3d_a = punto_3d(izq.landmarks[8], cam, escala_a)
    p3d_b = punto_3d(der.landmarks[8], cam, escala_b)

    med = calcular_figura(state.figura, p3d_a, p3d_b)
    f2d = construir_figura_2d(state.figura, pt_a_s, pt_b_s)
    return FiguraViva(f2d, med, pt_a_s, pt_b_s)


def _fijar_figura(state: WhiteboardState) -> None:
    if state.fig_actual is None:
        return
    state.push_undo()
    dibujar_figura(state.canvas, state.fig_actual.figura2d, state.get_color(), state.effective_brush())
    state.dirty = True


def dibujar_figura(img: np.ndarray, fig: Figura2D, color: ColorTuple, grosor: int) -> None:
    if fig.tipo is TipoFigura.CIRCULO:
        c = tuple(fig.centro.astype(int))
        r = max(1, int(round(fig.radio)))
        cv2.circle(img, c, r, color, grosor, cv2.LINE_AA)
    elif fig.tipo is TipoFigura.LINEA:
        p1 = tuple(fig.puntos[0].astype(int))
        p2 = tuple(fig.puntos[1].astype(int))
        cv2.line(img, p1, p2, color, grosor, cv2.LINE_AA)
    else:
        pts = fig.puntos.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=grosor, lineType=cv2.LINE_AA)


def _actualizar_intencion_figura(state: WhiteboardState, dos_indices: bool) -> None:
    if dos_indices:
        state.fig_on += 1
        state.fig_off = 0
        if not state.fig_activa and state.fig_on >= FIG_CONFIRM_FRAMES:
            state.fig_activa = True
            state.suavizador.reset()
        return

    state.fig_on = 0
    if state.fig_activa:
        state.fig_off += 1
        if state.fig_off >= FIG_RELEASE_FRAMES:
            if state.auto_fijar:
                _fijar_figura(state)
            state.fig_activa = False
            state.fig_off = 0
            state.fig_actual = None
            state.suavizador.reset()


def _calcular_grosor_pinch(mano_izq: ManoPizarra) -> Optional[int]:
    pts = mano_izq.puntos
    dist = get_distance(pts[4], pts[8])
    t = (dist - PINCH_PX_MIN) / max(PINCH_PX_MAX - PINCH_PX_MIN, 1)
    t = float(np.clip(t, 0.0, 1.0))
    return int(BRUSH_MIN + t * (BRUSH_MAX - BRUSH_MIN))


# ── Handlers de Modo ──────────────────────────────────────────────────────────
def _handle_modo_figura(
    state: WhiteboardState,
    manos: List[ManoPizarra],
    cam: ModeloCamara,
) -> None:
    apuntando = [m for m in manos if m.estado.apuntando]
    _actualizar_intencion_figura(state, len(apuntando) >= 2)

    if state.fig_activa and len(apuntando) >= 2:
        medida = _medir_figura(state, apuntando, cam)
        if medida is not None:
            state.fig_actual = medida

    state.prev_point = None
    state.stroke_length = 0.0
    if state.fig_activa:
        state.current = HandState("FIGURE", apuntando=True)
    elif len(apuntando) == 1:
        state.current = HandState("FIGURA_1MANO", idx_up=True, apuntando=True)
    else:
        state.current = get_empty_state()


def _handle_modo_dibujo(
    state: WhiteboardState,
    manos: List[ManoPizarra],
) -> None:
    izquierdas = [m for m in manos if m.handedness == "Left"]
    if izquierdas:
        state.pinch_brush_override = _calcular_grosor_pinch(izquierdas[0])
    else:
        state.pinch_brush_override = None

    _PRIORIDAD = {"ERASING": 3, "DRAWING": 2, "HOVER": 1, "IDLE": 0}
    if not manos:
        state.prev_point = None
        state.current = get_empty_state()
        state.modo_previo_draw = "IDLE"
        state.stroke_length = 0.0
        return

    primaria = max(manos, key=lambda m: _PRIORIDAD.get(m.estado.mode, 0))
    state.current = primaria.estado
    modo = primaria.estado.mode
    cursor = smooth_cursor(state.prev_point, primaria.puntos[8], SMOOTH_FACTOR)

    if modo == "DRAWING":
        if state.modo_previo_draw != "DRAWING":
            state.push_undo()
            state.stroke_length = 0.0

        brush = state.effective_brush()
        col = state.get_color()

        if state.prev_point is not None:
            dist = float(np.linalg.norm(cursor - state.prev_point))
            state.stroke_length += dist

            # Interpolación continua de alta densidad para trazo estilizado y fluido
            pasos = max(1, int(np.ceil(dist / 2.0)))
            p_ant = state.prev_point

            for s in range(1, pasos + 1):
                t = s / pasos
                p_inter = p_ant * (1.0 - t) + cursor * t
                p_prev_inter = p_ant * (1.0 - (s - 1) / pasos) + cursor * ((s - 1) / pasos)
                pt1 = tuple(np.round(p_prev_inter).astype(int))
                pt2 = tuple(np.round(p_inter).astype(int))

                cv2.line(state.canvas, pt1, pt2, col, brush, lineType=cv2.LINE_AA)
                cv2.circle(state.canvas, pt2, max(brush // 2, 1), col, -1, lineType=cv2.LINE_AA)

            state.dirty = True
        else:
            pt = tuple(np.round(cursor).astype(int))
            cv2.circle(state.canvas, pt, max(brush // 2, 1), col, -1, lineType=cv2.LINE_AA)
            state.dirty = True

        state.prev_point = cursor

    elif modo == "ERASING":
        cv2.circle(state.canvas, tuple(cursor.astype(int)), state.eraser_size,
                   (0, 0, 0), -1, lineType=cv2.LINE_AA)
        state.prev_point = None
        state.stroke_length = 0.0

    else:
        state.prev_point = None
        state.stroke_length = 0.0

    state.modo_previo_draw = modo


def update_state(
    state: WhiteboardState,
    manos: List[ManoPizarra],
    cam: ModeloCamara,
) -> None:
    if state.modo is WhiteboardMode.FIGURA:
        _handle_modo_figura(state, manos, cam)
    else:
        _handle_modo_dibujo(state, manos)


# ── Renderizado y HUD ─────────────────────────────────────────────────────────
def compose_image(frame: np.ndarray, state: WhiteboardState) -> np.ndarray:
    base = cv2.convertScaleAbs(frame, alpha=CAM_CONTRAST, beta=CAM_BRIGHTNESS)
    if not state.dirty:
        return base
    gray = cv2.cvtColor(state.canvas, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)[1] > 0
    blended = cv2.addWeighted(base, BLEND_FRAME_WEIGHT, state.canvas, BLEND_CANVAS_WEIGHT, 0)
    base[mask] = blended[mask]
    return base


def _panel_alfa(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.78, color=(18, 18, 22)) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.0 - alpha, np.full_like(roi, color), alpha, 0)


def _etiqueta_badge(
    img: np.ndarray,
    txt: str,
    x: int,
    y: int,
    col_bg: Tuple[int, int, int] = (20, 20, 25),
    col_fg: Tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.44
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = 1
    (tw, th), bl = cv2.getTextSize(txt, font, scale, thick)
    h, w = img.shape[:2]
    x1, y1 = max(0, x - 4), max(0, y - th - 5)
    x2, y2 = min(w, x + tw + 6), min(h, y + bl + 3)
    if x2 > x1 and y2 > y1:
        _panel_alfa(img, x1, y1, x2, y2, alpha=0.82, color=col_bg)
        cv2.rectangle(img, (x1, y1), (x2, y2), (70, 70, 90), 1)
        cv2.putText(img, txt, (x + 1, y - 2), font, scale, col_fg, thick, cv2.LINE_AA)


def _linea_punteada(img: np.ndarray, a: np.ndarray, b: np.ndarray, color: ColorTuple, paso: int = 10) -> None:
    n = max(int(np.linalg.norm(b - a) // paso), 1)
    for i in range(0, n, 2):
        p1 = a + (b - a) * (i / n)
        p2 = a + (b - a) * (min(i + 1, n) / n)
        cv2.line(img, tuple(p1.astype(int)), tuple(p2.astype(int)), color, 1, cv2.LINE_AA)


def draw_figura_preview(out: np.ndarray, fig: FiguraViva, color: ColorTuple) -> None:
    """
    Renderiza figuras geométricas con vectores directos (cv2.arrowedLine),
    cálculo y dibujo de arcos para ángulos internos, y etiquetas de medidas.
    """
    f2 = fig.figura2d
    m = fig.medidas
    seg = m.segmento
    pts = f2.puntos

    # 1. Trazado geométrico y vectores direccionales
    if f2.tipo is TipoFigura.LINEA:
        p1 = tuple(fig.a_px.astype(int))
        p2 = tuple(fig.b_px.astype(int))
        cv2.arrowedLine(out, p1, p2, color, 2, tipLength=0.06, line_type=cv2.LINE_AA)
        dx = float(fig.b_px[0] - fig.a_px[0])
        dy = float(fig.b_px[1] - fig.a_px[1])
        mag_px = float(np.hypot(dx, dy))
        pm = ((fig.a_px + fig.b_px) / 2.0).astype(int)
        _etiqueta_badge(
            out,
            f"v = ({dx:+.0f}, {dy:+.0f}) | |v|={mag_px:.1f}px ({seg.distancia_3d_m*100:.1f}cm)",
            pm[0], pm[1] - 12,
            col_bg=(15, 30, 45), col_fg=(0, 220, 255)
        )

    elif f2.tipo is TipoFigura.CIRCULO:
        c = tuple(f2.centro.astype(int))
        r = max(1, int(round(f2.radio)))
        cv2.circle(out, c, r, color, 2, cv2.LINE_AA)
        p_circ = tuple(fig.b_px.astype(int))
        cv2.arrowedLine(out, c, p_circ, (0, 215, 255), 2, tipLength=0.08, line_type=cv2.LINE_AA)
        pm = ((f2.centro + fig.b_px) / 2.0).astype(int)
        _etiqueta_badge(
            out,
            f"Radio: {f2.radio:.1f}px ({seg.distancia_3d_m*50:.1f}cm)",
            pm[0], pm[1] - 12,
            col_bg=(15, 30, 45), col_fg=(0, 220, 255)
        )

    else:  # Polígonos: CUADRADO, TRIANGULO
        n_pts = len(pts)
        for i in range(n_pts):
            p_curr = pts[i]
            p_next = pts[(i + 1) % n_pts]
            p_prev = pts[(i - 1) % n_pts]

            # Vector direccional del lado
            cv2.arrowedLine(out, tuple(p_curr.astype(int)), tuple(p_next.astype(int)),
                            color, 2, tipLength=0.06, line_type=cv2.LINE_AA)

            # Etiqueta de dimensión de cada lado
            len_px = float(np.linalg.norm(p_next - p_curr))
            pm = ((p_curr + p_next) / 2.0).astype(int)
            _etiqueta_badge(out, f"L = {len_px:.1f}px", pm[0], pm[1] - 10,
                            col_bg=(20, 25, 35), col_fg=(230, 230, 240))

            # Cálculo y trazado de ángulo interno en cada vértice
            u = p_prev - p_curr
            v = p_next - p_curr
            nu = max(float(np.linalg.norm(u)), 1e-4)
            nv = max(float(np.linalg.norm(v)), 1e-4)
            cos_t = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
            ang_deg = float(np.degrees(np.arccos(cos_t)))

            ang_u = float(np.degrees(np.arctan2(u[1], u[0])))
            ang_v = float(np.degrees(np.arctan2(v[1], v[0])))
            diff = (ang_v - ang_u) % 360.0
            if diff <= 180.0:
                s_ang, e_ang = ang_u, ang_u + diff
            else:
                s_ang, e_ang = ang_v, ang_v + (360.0 - diff)

            cv2.ellipse(out, tuple(p_curr.astype(int)), (22, 22), 0,
                        s_ang, e_ang, (0, 255, 200), 2, cv2.LINE_AA)
            _etiqueta_badge(out, f"{ang_deg:.1f}°", int(p_curr[0] + 12), int(p_curr[1] - 12),
                            col_bg=(15, 35, 30), col_fg=(0, 255, 200))

    # Puntos de control extremos
    _linea_punteada(out, fig.a_px, fig.b_px, (255, 255, 255))
    for p in (fig.a_px, fig.b_px):
        c = (int(p[0]), int(p[1]))
        cv2.circle(out, c, 8, color, -1, cv2.LINE_AA)
        cv2.circle(out, c, 8, (255, 255, 255), 2, cv2.LINE_AA)

    # 2. Panel HUD Geométrico con fondo semitransparente
    dx_total = float(fig.b_px[0] - fig.a_px[0])
    dy_total = float(fig.b_px[1] - fig.a_px[1])
    mag_total = float(np.hypot(dx_total, dy_total))

    lineas = [
        f"GEOMETRIA 3D: {m.tipo.value.upper()}",
        f"Vector Base : ({dx_total:+.0f}, {dy_total:+.0f}) | |V|={mag_total:.1f}px",
        f"Distancia 3D: {seg.distancia_3d_m * 100:6.1f} cm",
        f"Distancia XY: {seg.distancia_plano_m * 100:6.1f} cm (dZ {seg.delta_z_m * 100:+.1f})",
        f"Perimetro   : {m.perimetro_3d_m * 100:6.1f} cm",
        f"Area 3D     : {m.area_3d_m2 * 1e4:6.1f} cm^2",
        f"Area Plano  : {m.area_proyectada_m2 * 1e4:6.1f} cm^2",
        f"Orientacion : Roll {seg.roll_deg:+.1f}° | Pitch {seg.pitch_deg:+.1f}°",
    ]

    if f2.tipo is TipoFigura.CIRCULO:
        x_min, x_max = f2.centro[0] - f2.radio, f2.centro[0] + f2.radio
        y_min = f2.centro[1] - f2.radio
    else:
        x_min, x_max = float(f2.puntos[:, 0].min()), float(f2.puntos[:, 0].max())
        y_min = float(f2.puntos[:, 1].min())

    ph, pw, linea_h = len(lineas) * 22 + 16, 350, 22
    h, w = out.shape[:2]
    px = int(x_max + 18)
    if px + pw > w:
        px = int(x_min - pw - 18)
    px = int(np.clip(px, 6, max(w - pw - 6, 6)))
    py = int(np.clip(y_min, 6, max(h - ph - 6, 6)))

    _panel_alfa(out, px, py, px + pw, py + ph, alpha=0.85)
    cv2.rectangle(out, (px, py), (px + pw, py + ph), (0, 215, 255), 1)

    for i, txt in enumerate(lineas):
        col = (0, 215, 255) if i == 0 else (240, 240, 245)
        cv2.putText(out, txt, (px + 10, py + 20 + i * linea_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)


def draw_pizarra_cursor(
    out: np.ndarray,
    manos: List[ManoPizarra],
    state: WhiteboardState,
) -> None:
    """Dibuja cursores dinámicos, retículos, indicadores de grosor/longitud y esqueleto."""
    if not manos:
        h, w = out.shape[:2]
        _etiqueta_badge(
            out, "Coloca tu mano frente a la camara para interactuar",
            w // 2 - 180, h - 30,
            col_bg=(20, 20, 25), col_fg=(180, 180, 190)
        )
        return

    for m in manos:
        dibujar_esqueleto_mano(out, m.puntos)
        pt = m.puntos[8]
        modo_gesto = m.estado.mode

        if state.modo is WhiteboardMode.DIBUJO:
            brush = state.effective_brush()
            col = state.get_color()

            # Indicador de tamaño real del pincel en la punta del dedo
            cv2.circle(out, pt, max(brush, 3), col, 1, cv2.LINE_AA)

            if modo_gesto == "DRAWING":
                cv2.circle(out, pt, max(brush, 4), col, -1, cv2.LINE_AA)
                cv2.circle(out, pt, max(brush + 3, 7), (255, 255, 255), 2, cv2.LINE_AA)

                # Badge indicador con grosor y longitud acumulada del trazo
                info_trazo = f"Pincel: {brush}px | Long: {int(state.stroke_length)}px"
                _etiqueta_badge(out, info_trazo, pt[0] + 16, pt[1] - 12,
                                col_bg=(15, 30, 20), col_fg=(80, 240, 120))

            elif modo_gesto == "HOVER":
                r = max(brush + 6, 8)
                cv2.circle(out, pt, r, (220, 200, 0), 2, cv2.LINE_AA)
                cv2.circle(out, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.line(out, (pt[0] - r - 4, pt[1]), (pt[0] + r + 4, pt[1]), (220, 200, 0), 1, cv2.LINE_AA)
                cv2.line(out, (pt[0], pt[1] - r - 4), (pt[0], pt[1] + r + 4), (220, 200, 0), 1, cv2.LINE_AA)
                info_hover = f"HOVER | Pincel: {brush}px"
                _etiqueta_badge(out, info_hover, pt[0] + 16, pt[1] - 12,
                                col_bg=(30, 30, 15), col_fg=(240, 220, 40))

            elif modo_gesto == "ERASING":
                cv2.circle(out, pt, state.eraser_size, (50, 50, 220), 2, cv2.LINE_AA)
                _etiqueta_badge(out, f"BORRADOR ({state.eraser_size}px)", pt[0] + 16, pt[1] - 12,
                                col_bg=(40, 15, 20), col_fg=(240, 80, 80))
            else:
                cv2.circle(out, pt, 4, (160, 160, 170), -1, cv2.LINE_AA)

        elif state.modo is WhiteboardMode.FIGURA:
            if m.estado.apuntando:
                cv2.circle(out, pt, 9, (0, 215, 255), 2, cv2.LINE_AA)
                cv2.circle(out, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                if not state.fig_activa:
                    _etiqueta_badge(out, "Vertice 1 (Levanta otra mano)", pt[0] + 14, pt[1] - 10,
                                    col_bg=(15, 25, 40), col_fg=(0, 215, 255))


def _draw_cursor_hover(out: np.ndarray, manos: List[ManoPizarra],
                       brush: int, color: ColorTuple, state: Optional[WhiteboardState] = None) -> None:
    if state is not None:
        draw_pizarra_cursor(out, manos, state)
        return
    for m in manos:
        if m.estado.mode in ("HOVER", "DRAWING"):
            pt = m.puntos[8]
            cv2.circle(out, pt, brush + 4, color, 2, cv2.LINE_AA)
            cv2.circle(out, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
            break


def draw_hud(
    frame: np.ndarray,
    state: WhiteboardState,
    fps: float,
    show_help: bool,
    aviso: str = "",
) -> None:
    """HUD superior con estilo institucional y notificación breve de guardado."""
    modo = state.modo
    name, color = PALETTE[state.color_idx]

    # Panel HUD superior
    hud_h = 175 if show_help else 96
    _panel_alfa(frame, 18, 16, 810, 16 + hud_h, alpha=0.82)
    cv2.rectangle(frame, (18, 16), (810, 16 + hud_h), modo.color_hud(), 2)

    # Línea 1: Modo activo y FPS
    cv2.putText(
        frame,
        f"PIZARRA VIRTUAL | {modo.label()} | {fps:.1f} FPS",
        (34, 44),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, modo.color_hud(), 2, cv2.LINE_AA,
    )

    # Línea 2: Gesto detectado
    gesto_col = {
        "DRAWING":      (60, 220, 100),
        "HOVER":        (200, 200, 60),
        "ERASING":      (80, 80, 240),
        "FIGURE":       (0, 215, 255),
        "FIGURA_1MANO": (240, 180, 20),
    }.get(state.current.mode, (180, 180, 180))

    gesto_texto = {
        "DRAWING":      "DIBUJANDO (Indice apoyado en el aire)",
        "HOVER":        "HOVER (Mueve cursor sin rayar: Indice + Medio)",
        "ERASING":      "BORRADOR (Palma abierta)",
        "FIGURE":       "PROYECTANDO VECTORES Y FIGURA 3D (2 Indices)",
        "FIGURA_1MANO": "PUNTO 1 FIJADO (Levanta tu otra mano)",
        "IDLE":         "REPOSO (Apunta con el indice para dibujar)",
    }.get(state.current.mode, f"Gesto: {state.current.mode}")

    cv2.putText(
        frame,
        gesto_texto,
        (34, 68),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, gesto_col, 1, cv2.LINE_AA,
    )

    # Línea 3: Herramienta y paleta
    cv2.circle(frame, (44, 90), 8, color, -1)
    cv2.circle(frame, (44, 90), 8, (255, 255, 255), 1)
    brush_info = state.effective_brush()
    pinch_tag = " [pinch]" if state.pinch_brush_override is not None else ""
    fijar = "ON" if state.auto_fijar else "OFF"
    cv2.putText(
        frame,
        (f"Color: {name} | Pincel: {brush_info}px{pinch_tag} | "
         f"Borrador: {state.eraser_size}px | Figura: {state.figura.value} (Auto-fijar {fijar})"),
        (62, 94),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1, cv2.LINE_AA,
    )

    # Notificación de guardado centrada en la pantalla
    if aviso:
        bw, bh = 540, 44
        bx = (frame.shape[1] - bw) // 2
        by = 12
        _panel_alfa(frame, bx, by, bx + bw, by + bh, alpha=0.90, color=(15, 30, 20))
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (60, 220, 100), 2)
        txt_aviso = "✓  " + aviso.replace("\n", "  |  ")
        cv2.putText(frame, txt_aviso, (bx + 14, by + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 220, 100), 1, cv2.LINE_AA)

    # Ayuda de teclado
    if show_help:
        cv2.putText(
            frame,
            "M: Cambiar modo | 1-6: Color | +/-: Pincel | ,/.: Borrador | C: Limpiar | U: Deshacer | S: Guardar PNG",
            (34, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "G: Siguiente figura | F: Auto-fijar | Tab: HUD | H: Ayuda | Q/ESC: Salir",
            (34, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA,
        )


# ── Bucle principal ────────────────────────────────────────────────────────────
def ejecutar_pizarra_virtual() -> None:
    """
    Punto de entrada principal de la Pizarra Virtual interactiva.
    1. Selector interactivo de cámara o apertura optimizada.
    2. Detección con MediaPipe HandLandmarker.
    3. Máquina de estados (Modo Figuras / Modo Dibujo).
    4. Render con canvas separado + addWeighted.
    """
    # Solo para ejecutar la pizarra sola; KineSign usa su propia cámara.
    from utils.camera import abrir_camara_optimizada, selector_camara

    try:
        ensure_model(MODEL_URL, MODEL_PATH)
        detector = create_detector(MODEL_PATH)
    except Exception as exc:
        print(f"[Error] No se pudo iniciar el detector de la pizarra: {exc}")
        return

    fuente = selector_camara()
    cam = abrir_camara_optimizada(source=fuente, threaded=True)
    if cam is None:
        print("[Error] No se pudo abrir ninguna fuente de video para la Pizarra Virtual.")
        detector.close()
        return

    if cam.es_fallback:
        print(f"[Aviso] Usando cámara de fallback (índice {cam.fallback_index}).")

    state = WhiteboardState(WINDOW_W, WINDOW_H)
    modelo_cam = ModeloCamara(WINDOW_W, WINDOW_H)
    reloj = RelojVideo()
    flags = {"hud": True, "help": True}
    aviso, t_aviso = "", 0.0
    fps, t_prev = 0.0, time.time()

    try:
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                    break
                continue

            # Normalizar tamaño
            if frame.shape[1] != WINDOW_W or frame.shape[0] != WINDOW_H:
                frame = cv2.resize(frame, (WINDOW_W, WINDOW_H))
            frame = cv2.flip(frame, 1)

            # Detección
            manos = detectar_manos(frame, detector, reloj)
            update_state(state, manos, modelo_cam)

            # Composición
            out = compose_image(frame, state)

            # Preview
            if state.modo is WhiteboardMode.FIGURA and state.fig_activa and state.fig_actual:
                draw_figura_preview(out, state.fig_actual, state.get_color())

            # Cursor de hover
            if state.modo is WhiteboardMode.DIBUJO:
                _draw_cursor_hover(out, manos, state.effective_brush(), state.get_color())

            # FPS suavizados usando time.time() y renderizado directo en OpenCV
            ahora = time.time()
            dt = max(ahora - t_prev, 1e-6)
            fps_inst = 1.0 / dt
            fps = (0.9 * fps + 0.1 * fps_inst) if fps > 0.0 else fps_inst
            t_prev = ahora

            if aviso and time.time() - t_aviso > 3.5:
                aviso = ""

            if flags["hud"]:
                draw_hud(out, state, fps, flags["help"], aviso)

            cv2.putText(
                out,
                f"FPS: {fps:.1f}",
                (max(10, out.shape[1] - 145), 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 255, 128),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, out)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                break
            elif key == 9:  # Tab
                flags["hud"] = not flags["hud"]
            elif key in (ord("h"), ord("H")):
                flags["help"] = not flags["help"]
            elif key in (ord("m"), ord("M")):
                state.cambiar_modo()
            elif key in (ord("c"), ord("C")):
                state.clear()
            elif key in (ord("u"), ord("U")):
                state.undo_last()
            elif key in (ord("s"), ord("S")):
                _, n_c = save_canvas(state.canvas, BASE_DIR, out)
                aviso, t_aviso = f"¡Captura guardada con éxito! ({n_c})", time.time()
            elif key in (ord("g"), ord("G")):
                state.figura = state.figura.siguiente()
            elif key in (ord("f"), ord("F")):
                state.auto_fijar = not state.auto_fijar
            elif key in (ord("+"), ord("]")):
                state.brush_size = min(BRUSH_MAX, state.brush_size + BRUSH_STEP_KEY)
            elif key in (ord("-"), ord("[")):
                state.brush_size = max(BRUSH_MIN, state.brush_size - BRUSH_STEP_KEY)
            elif key == ord(","):
                state.eraser_size = max(10, state.eraser_size - 4)
            elif key == ord("."):
                state.eraser_size = min(120, state.eraser_size + 4)
            elif ord("1") <= key <= ord("5"):
                state.color_idx = key - ord("1")
    finally:
        cam.release()
        detector.close()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)

