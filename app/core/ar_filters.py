"""
Anti Gravity — Filtros AR con Control 100% Gestual
════════════════════════════════════════════════════════════════

ARQUITECTURA
────────────
  • Recibe mp_results PRE-CALCULADOS del VisionEngine (instancia única de MediaPipe).
  • Sin HandTracker propio → cero reinicializaciones → sin congelamientos.
  • Implementa on_enter() / on_exit() para limpieza de estado en cambio de módulo.

INTERACCIÓN (sin teclado)
──────────────────────────
  ROI DINÁMICA — EFECTO ESPEJO MÁGICO
    · Mano izquierda con SOLO el índice extendido  → esquina A del recuadro
    · Mano derecha  con SOLO el índice extendido  → esquina B del recuadro
    · El recuadro se recalcula en cada frame entre los dos puntos.
    · El filtro se aplica EXCLUSIVAMENTE dentro de esa área.

  GESTO GATILLO — PUÑO CERRADO (Closed Fist) mano derecha
    · Condición matemática (independiente de orientación):
        Para cada dedo (índice, medio, anular, meñique):
          dist(muñeca → punta) < dist(muñeca → PIP)
        Si los 4 cumplen → puño detectado.
    · Se exige PUNO_FRAMES_MIN frames consecutivos de puño (anti-ruido).
    · Cooldown COOLDOWN_S segundos tras cada cambio.

FILTROS DISPONIBLES (9 + modo Normal)
    Normal, Desenfoque, Neon, Termico, Pixelado,
    Sepia, Boceto, Granulado, Negativo, MotionBlur
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from utils.drawing import superponer_rectangulo_alfa

logger = logging.getLogger(__name__)

# ── Constantes ────────────────────────────────────────────────────────────────
COOLDOWN_S       = 1.5   # segundos de anti-rebote tras cambio de filtro
PUNO_FRAMES_MIN  = 3     # frames consecutivos de puño requeridos (anti-ruido)
MIN_ROI_PX       = 30    # tamaño mínimo (px) del ROI para activar el filtro

# ── Paleta HUD ────────────────────────────────────────────────────────────────
C_CYAN   = (255, 210, 0)    # BGR cian
C_GREEN  = (60,  220, 100)
C_ORANGE = (20,  140, 255)
C_WHITE  = (235, 235, 235)
C_GRAY   = (140, 140, 150)
C_RED    = (60,  60,  230)

# ── Catálogo de filtros ───────────────────────────────────────────────────────
FILTROS = [
    "Normal",
    "Desenfoque",
    "Neon",
    "Termico",
    "Pixelado",
    "Sepia",
    "Boceto",
    "Granulado",
    "Negativo",
    "MotionBlur",
]

ICONOS_FILTRO = {
    "Normal":      "[ ]",
    "Desenfoque":  "[~]",
    "Neon":        "[N]",
    "Termico":     "[T]",
    "Pixelado":    "[P]",
    "Sepia":       "[S]",
    "Boceto":      "[B]",
    "Granulado":   "[G]",
    "Negativo":    "[!]",
    "MotionBlur":  "[M]",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Detección de gestos (orientación-independiente)
# ═══════════════════════════════════════════════════════════════════════════════

def _dist_lm(a, b) -> float:
    """Distancia euclidiana entre dos landmarks normalizados."""
    return math.hypot(a.x - b.x, a.y - b.y)


def _dedo_flexionado(lms, tip: int, pip: int) -> bool:
    """
    Detecta si un dedo está flexionado comparando distancias a la muñeca.
    Funciona independientemente de la orientación de la mano.

    Condición: dist(muñeca → punta) < dist(muñeca → PIP)
    Si la punta está MÁS CERCA de la muñeca que el PIP → dedo doblado (puño).
    """
    wrist = lms[0]
    return _dist_lm(wrist, lms[tip]) < _dist_lm(wrist, lms[pip])


def _es_puno(lms) -> bool:
    """
    Puño cerrado: los 4 dedos no-pulgar están flexionados.
    Pares (punta, PIP): índice (8,6), medio (12,10), anular (16,14), meñique (20,18).
    """
    return all(_dedo_flexionado(lms, t, p) for t, p in
               [(8, 6), (12, 10), (16, 14), (20, 18)])


def _es_solo_indice(lms) -> bool:
    """
    Solo el índice extendido: el índice NO flexionado, los demás SÍ.
    Permite al usuario definir un punto con el dedo índice.
    """
    indice_ext  = not _dedo_flexionado(lms, 8, 6)
    medio_flex  = _dedo_flexionado(lms, 12, 10)
    anular_flex = _dedo_flexionado(lms, 16, 14)
    meni_flex   = _dedo_flexionado(lms, 20, 18)
    return indice_ext and medio_flex and anular_flex and meni_flex


def _lm_px(lm, w: int, h: int) -> Tuple[int, int]:
    return int(lm.x * w), int(lm.y * h)


# ═══════════════════════════════════════════════════════════════════════════════
#  Aplicación de filtros sobre ROI
# ═══════════════════════════════════════════════════════════════════════════════

def _aplicar_filtro(roi: np.ndarray, nombre: str) -> np.ndarray:
    """
    Aplica el filtro `nombre` sobre la región de interés `roi`.
    Devuelve la ROI procesada; si el ROI está vacío, lo devuelve sin cambios.
    """
    if roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
        return roi

    if nombre == "Normal":
        return roi

    if nombre == "Desenfoque":
        # Desenfoque gaussiano fuerte
        k = 31   # kernel impar fijo para consistencia
        return cv2.GaussianBlur(roi, (k, k), 0)

    if nombre == "Neon":
        # Bordes Canny + colorización cian sobre fondo oscuro
        gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        dark  = (roi * 0.12).astype(np.uint8)
        neon  = dark.copy()
        neon[:, :, 0] = np.maximum(dark[:, :, 0], edges)   # canal B
        neon[:, :, 1] = np.maximum(dark[:, :, 1], edges)   # canal G (cian)
        neon[:, :, 2] = dark[:, :, 2]                       # sin rojo
        return neon

    if nombre == "Termico":
        # Pseudocolor térmico JET
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    if nombre == "Pixelado":
        h_r, w_r = roi.shape[:2]
        factor = max(2, min(w_r, h_r) // 18)
        small  = cv2.resize(roi, (max(1, w_r // factor), max(1, h_r // factor)),
                            interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w_r, h_r), interpolation=cv2.INTER_NEAREST)

    if nombre == "Sepia":
        k = np.array([[0.131, 0.534, 0.272],
                      [0.168, 0.686, 0.349],
                      [0.189, 0.769, 0.393]], dtype=np.float32)
        sepia = cv2.transform(roi.astype(np.float32), k)
        return np.clip(sepia, 0, 255).astype(np.uint8)

    if nombre == "Boceto":
        # Pencil sketch: divide el gris por su versión invertida y desenfocada
        gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        inv     = cv2.bitwise_not(gray)
        blurred = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch  = cv2.divide(gray, cv2.bitwise_not(blurred), scale=256.0)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    if nombre == "Granulado":
        noise = np.random.normal(0, 40, roi.shape).astype(np.int16)
        return np.clip(roi.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if nombre == "Negativo":
        return cv2.bitwise_not(roi)

    if nombre == "MotionBlur":
        k = 25
        kernel = np.zeros((k, k))
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(roi, -1, kernel)

    return roi   # fallback


# ═══════════════════════════════════════════════════════════════════════════════
#  Helpers de render
# ═══════════════════════════════════════════════════════════════════════════════

def _esquinas_roi(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                  color: Tuple[int, int, int], largo: int = 22, grosor: int = 3) -> None:
    """Dibuja decoraciones de esquina en el recuadro del ROI."""
    pts = [
        ((x1, y1), (x1 + largo, y1), (x1, y1 + largo)),
        ((x2, y1), (x2 - largo, y1), (x2, y1 + largo)),
        ((x1, y2), (x1 + largo, y2), (x1, y2 - largo)),
        ((x2, y2), (x2 - largo, y2), (x2, y2 - largo)),
    ]
    for corner, p1, p2 in pts:
        cv2.line(img, corner, p1, color, grosor, cv2.LINE_AA)
        cv2.line(img, corner, p2, color, grosor, cv2.LINE_AA)


def _etiqueta_roi(img: np.ndarray, texto: str, x1: int, y1: int) -> None:
    """Etiqueta semitransparente dentro del ROI con el nombre del filtro."""
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    px, py = x1 + 8, y1 + th + 8
    superponer_rectangulo_alfa(img, px - 4, py - th - 4, px + tw + 4, py + 4,
                               color=(10, 10, 15), alpha=0.72)
    cv2.putText(img, texto, (px, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_CYAN, 1, cv2.LINE_AA)


def _punto_control(img: np.ndarray, cx: int, cy: int,
                   color_inner: Tuple, label: str) -> None:
    """Punto de control en la punta del índice con etiqueta."""
    cv2.circle(img, (cx, cy), 12, color_inner, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 12, C_WHITE, 2, cv2.LINE_AA)
    cv2.putText(img, label, (cx + 16, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color_inner, 1, cv2.LINE_AA)


def _draw_hud(
    out: np.ndarray,
    w: int, h: int,
    filtro_nombre: str,
    roi_activa: bool,
    en_cooldown: bool,
    cooldown_restante: float,
    aviso_txt: str,
    aviso_activo: bool,
    mano_izq: bool,
    mano_der: bool,
    puno_frames: int,
) -> None:
    """Dibuja el HUD completo de Filtros AR."""

    # ── Topbar ────────────────────────────────────────────────────────────────
    superponer_rectangulo_alfa(out, 0, 0, w, 68, color=(10, 10, 15), alpha=0.85)
    cv2.rectangle(out, (0, 0), (w, 68), (40, 40, 60), 1)

    icono = ICONOS_FILTRO.get(filtro_nombre, "[ ]")
    cv2.putText(out, f"ANTI GRAVITY — FILTROS AR", (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, C_CYAN, 2, cv2.LINE_AA)
    cv2.putText(out, f"Filtro activo: {icono} {filtro_nombre}", (16, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, C_WHITE, 1, cv2.LINE_AA)

    # ROI status
    roi_col  = C_GREEN if roi_activa else C_GRAY
    roi_txt  = "ROI ACTIVA" if roi_activa else "Sin ROI"
    cv2.putText(out, f"● {roi_txt}", (w - 200, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, roi_col, 1, cv2.LINE_AA)

    # ── Indicador de cooldown / aviso ─────────────────────────────────────────
    if aviso_activo:
        superponer_rectangulo_alfa(out, w // 2 - 220, h // 2 - 36,
                                   w // 2 + 220, h // 2 + 36, alpha=0.85)
        cv2.rectangle(out, (w // 2 - 220, h // 2 - 36),
                      (w // 2 + 220, h // 2 + 36), C_CYAN, 2, cv2.LINE_AA)
        cv2.putText(out, aviso_txt, (w // 2 - 200, h // 2 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, C_CYAN, 2, cv2.LINE_AA)

    elif en_cooldown:
        # Barra de progreso de cooldown
        prog = max(0.0, 1.0 - cooldown_restante / COOLDOWN_S)
        bw   = 200
        bx   = w - bw - 16
        by   = 72
        superponer_rectangulo_alfa(out, bx - 4, by - 4, bx + bw + 4, by + 20, alpha=0.75)
        cv2.rectangle(out, (bx, by), (bx + bw, by + 14), (50, 50, 60), -1)
        cv2.rectangle(out, (bx, by), (bx + int(bw * prog), by + 14), C_ORANGE, -1)
        cv2.putText(out, "Cambiando...", (bx, by + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_ORANGE, 1, cv2.LINE_AA)

    # ── Indicador de gesto en progreso ────────────────────────────────────────
    if puno_frames > 0 and not en_cooldown:
        prog_puno = min(1.0, puno_frames / PUNO_FRAMES_MIN)
        cv2.putText(out, f"Puno detectado... {int(prog_puno * 100)}%",
                    (w - 310, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_ORANGE, 1, cv2.LINE_AA)

    # ── Estado de manos (indicadores visuales) ────────────────────────────────
    estado_izq = C_GREEN if mano_izq else C_GRAY
    estado_der = C_GREEN if mano_der else C_GRAY
    cv2.circle(out, (w - 48, 56), 7, estado_izq, -1, cv2.LINE_AA)
    cv2.putText(out, "Izq", (w - 40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, estado_izq, 1)
    cv2.circle(out, (w - 12, 56), 7, estado_der, -1, cv2.LINE_AA)
    cv2.putText(out, "Der", (w - 4, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, estado_der, 1)

    # ── Guía de gestos (bottombar) ────────────────────────────────────────────
    superponer_rectangulo_alfa(out, 0, h - 52, w, h, color=(10, 10, 15), alpha=0.82)
    cv2.putText(out,
                "IZQ: Indice solo = Esquina A   |   DER: Indice solo = Esquina B   |   DER: Puno cerrado = Cambiar filtro",
                (16, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_GRAY, 1, cv2.LINE_AA)
    cv2.putText(out,
                "Acerca manos = ROI pequena   |   Aleja manos = ROI grande   |   ESC = Volver",
                (16, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.43, C_GRAY, 1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════════
#  Procesador principal
# ═══════════════════════════════════════════════════════════════════════════════

class FiltrosARProcessor:
    """
    Módulo de Filtros AR — control 100% gestual.

    Se conecta al VisionEngine como ModuleProcessor, recibiendo:
      · frame BGR ya volteado y redimensionado.
      · mp_results: resultados de HandTracker compartido (MediaPipe Hands).

    Implementa on_enter() / on_exit() para el ciclo de vida del gestor de estados.
    """

    def __init__(self) -> None:
        self._filtro_idx    = 0
        self._ultimo_cambio = 0.0       # timestamp del último cambio de filtro
        self._puno_frames   = 0         # contador de frames consecutivos de puño
        self._aviso_txt     = ""
        self._t_aviso       = 0.0
        self._aviso_dur     = 2.0       # segundos que se muestra el aviso central

    @property
    def _nombre(self) -> str:
        return FILTROS[self._filtro_idx]

    @property
    def nombre(self) -> str:
        return FILTROS[self._filtro_idx]

    # ── Ciclo de vida ─────────────────────────────────────────────────────────

    def on_enter(self) -> None:
        """Reinicia el estado al activar este módulo."""
        self._filtro_idx    = 0
        self._ultimo_cambio = 0.0
        self._puno_frames   = 0
        self._aviso_txt     = ""
        logger.info("FiltrosARProcessor activado. Filtro inicial: %s", FILTROS[0])

    def on_exit(self) -> None:
        """Limpieza mínima al desactivar el módulo."""
        self._puno_frames = 0
        logger.info("FiltrosARProcessor desactivado.")

    def reset(self) -> None:
        self.on_enter()

    # ── Procesamiento por frame ───────────────────────────────────────────────

    def process(self, frame: np.ndarray, mp_results=None) -> np.ndarray:
        """
        Procesa un frame y devuelve el frame con el filtro AR aplicado.

        Parámetros
        ----------
        frame      : BGR en orientación normal y redimensionado por VisionEngine.
        mp_results : resultado de HandTracker.process() — MediaPipe Hands.
                     Contiene multi_hand_landmarks y multi_handedness.
        """
        out   = frame.copy()
        h, w  = out.shape[:2]
        ahora = time.time()

        en_cooldown        = (ahora - self._ultimo_cambio) < COOLDOWN_S
        cooldown_restante  = max(0.0, COOLDOWN_S - (ahora - self._ultimo_cambio))
        aviso_activo       = (ahora - self._t_aviso) < self._aviso_dur and bool(self._aviso_txt)

        # ── 1. Parsear landmarks de mano izquierda y derecha ─────────────────
        lm_izq = None    # landmarks list mano izquierda
        lm_der = None    # landmarks list mano derecha

        if mp_results and mp_results.multi_hand_landmarks:
            hands_info = mp_results.multi_handedness or []
            for i, hand_lms in enumerate(mp_results.multi_hand_landmarks):
                lms = hand_lms.landmark
                if i < len(hands_info):
                    label = hands_info[i].classification[0].label
                else:
                    label = "Right"
                if label == "Left":
                    lm_izq = lms
                else:
                    lm_der = lms

        # ── 2. Detección de GESTO GATILLO (puño derecho) ─────────────────────
        if lm_der is not None and not en_cooldown:
            if _es_puno(lm_der):
                self._puno_frames += 1
                if self._puno_frames >= PUNO_FRAMES_MIN:
                    # ¡Trigger! Cambiar al siguiente filtro
                    self._filtro_idx    = (self._filtro_idx + 1) % len(FILTROS)
                    self._ultimo_cambio = ahora
                    self._aviso_txt     = f"  {ICONOS_FILTRO[FILTROS[self._filtro_idx]]}  {FILTROS[self._filtro_idx]}  "
                    self._t_aviso       = ahora
                    self._puno_frames   = 0
                    en_cooldown         = True
                    cooldown_restante   = COOLDOWN_S
                    aviso_activo        = True
                    logger.info("Filtro cambiado a: %s", FILTROS[self._filtro_idx])
            else:
                self._puno_frames = 0   # reset si el puño se rompe
        else:
            if en_cooldown:
                self._puno_frames = 0

        # ── 3. ROI DINÁMICA con ambos índices ─────────────────────────────────
        roi_activa = False

        if lm_izq is not None and lm_der is not None:
            izq_apunta = _es_solo_indice(lm_izq)
            der_apunta = _es_solo_indice(lm_der)

            if izq_apunta and der_apunta:
                # Coordenadas en píxeles de las puntas de índice
                ax, ay = _lm_px(lm_izq[8], w, h)
                bx, by = _lm_px(lm_der[8], w, h)

                x1, y1 = max(0, min(ax, bx)), max(0, min(ay, by))
                x2, y2 = min(w - 1, max(ax, bx)), min(h - 1, max(ay, by))

                if (x2 - x1) > MIN_ROI_PX and (y2 - y1) > MIN_ROI_PX:
                    roi_activa = True
                    nombre_filtro = FILTROS[self._filtro_idx]

                    # Aplicar filtro solo en el ROI
                    roi    = out[y1:y2, x1:x2].copy()
                    filtrado = _aplicar_filtro(roi, nombre_filtro)
                    out[y1:y2, x1:x2] = filtrado

                    # Borde del recuadro
                    box_col = (0, 215, 255) if not en_cooldown else (20, 140, 255)
                    cv2.rectangle(out, (x1, y1), (x2, y2), box_col, 2, cv2.LINE_AA)
                    _esquinas_roi(out, x1, y1, x2, y2, box_col)

                    # Puntos de control en las puntas
                    _punto_control(out, ax, ay, (255, 120, 30), "IZQ")
                    _punto_control(out, bx, by, (30,  120, 255), "DER")

                    # Línea diagonal (diagonal del rectángulo)
                    cv2.line(out, (ax, ay), (bx, by), (*box_col[:2], 80), 1,
                             cv2.LINE_AA)

                    # Etiqueta del filtro dentro del ROI
                    if not aviso_activo:
                        _etiqueta_roi(out, f"{ICONOS_FILTRO[nombre_filtro]} {nombre_filtro}",
                                      x1, y1)

                    # Dimensiones del ROI en tiempo real
                    dim_txt = f"{x2 - x1} x {y2 - y1} px"
                    cv2.putText(out, dim_txt, (x1, y2 + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, C_GRAY, 1, cv2.LINE_AA)

        # ── 4. HUD completo ───────────────────────────────────────────────────
        _draw_hud(
            out, w, h,
            filtro_nombre    = FILTROS[self._filtro_idx],
            roi_activa       = roi_activa,
            en_cooldown      = en_cooldown,
            cooldown_restante= cooldown_restante,
            aviso_txt        = self._aviso_txt,
            aviso_activo     = aviso_activo,
            mano_izq         = lm_izq is not None,
            mano_der         = lm_der is not None,
            puno_frames      = self._puno_frames,
        )

        return out

    def on_key(self, key: int) -> bool:
        """Sin atajos de teclado en este módulo — control 100% gestual."""
        return False
