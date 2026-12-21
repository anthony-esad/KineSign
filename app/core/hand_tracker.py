"""
Extractor y rastreador de manos optimizado de alta precisión con MediaPipe.

Novedades de optimización extrema:
───────────────────────────────────
1. Desacoplamiento de Inferencia y Renderizado:
   - Procesa la inferencia de MediaPipe sobre una copia reducida (PROCESS_SCALE = 0.50)
     mediante cv2.INTER_NEAREST (interpolación ultra-rápida sin sobrecarga de CPU).
   - El fotograma original se mantiene en resolución nativa para un renderizado cristalino.
   - Pasa el buffer a C++ con el flag writeable=False para evitar copias en memoria.
2. Filtro Adaptativo Dinámico (One-Euro / EMA no lineal):
   - Elimina completamente el temblor (jitter) cuando la mano está quieta o se mueve lento,
     aumentando la suavidad en trazos finos y señas delicadas.
   - Responde al instante (cero lag ni efecto chicle) cuando la mano se mueve rápido,
     aumentando dinámicamente el factor alfa según la velocidad euclidiana de los landmarks.
3. Normalización Invariante a la Escala:
   - Proporciona métricas normalizadas divididas por el tamaño real de la palma
     (||P_0 - P_9||), logrando reconocimiento de gestos y pinza perfecto a cualquier distancia.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np

from config.settings import (
    EMA_ALPHA,
    EMA_ALPHA_MAX,
    EMA_ALPHA_MIN,
    EMA_VELOCITY_THRESHOLD,
    MP_MAX_NUM_HANDS,
    MP_MODEL_COMPLEXITY,
    MP_MIN_DETECTION_CONFIDENCE,
    MP_MIN_TRACKING_CONFIDENCE,
    PROCESS_SCALE,
)


def draw_hand_landmarks(frame_bgr: np.ndarray, hand_landmarks: Any) -> None:
    """Dibuja conexiones y puntos de la mano directamente con estilos optimizados."""
    mp.solutions.drawing_utils.draw_landmarks(
        frame_bgr,
        hand_landmarks,
        mp.solutions.hands.HAND_CONNECTIONS,
        mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
        mp.solutions.drawing_styles.get_default_hand_connections_style(),
    )


class AdaptiveLandmarkFilter:
    """
    Filtro adaptativo vectorial para los 21 landmarks de una mano (forma [21, 3]).
    Calcula la velocidad instantaneous de cada landmark y modula alpha entre
    alpha_min (suavizado máximo en reposo) y alpha_max (seguimiento instantáneo en movimiento rápido).
    """

    def __init__(
        self,
        alpha_min: float = EMA_ALPHA_MIN,
        alpha_max: float = EMA_ALPHA_MAX,
        v_threshold: float = EMA_VELOCITY_THRESHOLD,
    ) -> None:
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.v_threshold = max(float(v_threshold), 1e-4)
        self.prev_coords: Optional[np.ndarray] = None
        self.prev_time: Optional[float] = None

    def reset(self) -> None:
        self.prev_coords = None
        self.prev_time = None

    def filter(self, coords: np.ndarray, t: Optional[float] = None) -> np.ndarray:
        if t is None:
            t = time.monotonic()

        if self.prev_coords is None or self.prev_time is None:
            self.prev_coords = coords.copy()
            self.prev_time = t
            return coords.copy()

        dt = max(t - self.prev_time, 1e-4)
        self.prev_time = t

        # Distancia euclidiana normalizada recorrida por cada landmark en 3D
        diff = coords - self.prev_coords
        dist = np.linalg.norm(diff, axis=-1, keepdims=True)  # [21, 1]
        velocidad = dist / dt                                # [21, 1]

        # Función de modulación suave sigmoidal / Cauchy cuadrática
        ratio = (velocidad / self.v_threshold) ** 2
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * (ratio / (1.0 + ratio))

        # Filtrado in-place
        filtrado = alpha * coords + (1.0 - alpha) * self.prev_coords
        self.prev_coords = filtrado.copy()
        return filtrado


class HandTracker:
    """
    Envoltorio de alto rendimiento para MediaPipe Hands con inferencia desacoplada,
    suavizado adaptativo dinámico y normalización métrica invariant a la escala.
    """

    def __init__(
        self,
        max_num_hands: int = MP_MAX_NUM_HANDS,
        detection_conf: float = MP_MIN_DETECTION_CONFIDENCE,
        tracking_conf: float = MP_MIN_TRACKING_CONFIDENCE,
        complexity: int = MP_MODEL_COMPLEXITY,
        scale_factor: float = PROCESS_SCALE,
        alpha_min: float = EMA_ALPHA_MIN,
        alpha_max: float = EMA_ALPHA_MAX,
        v_threshold: float = EMA_VELOCITY_THRESHOLD,
    ) -> None:
        self.scale_factor = float(scale_factor)
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            model_complexity=complexity,
            min_detection_confidence=max(0.75, float(detection_conf)),
            min_tracking_confidence=max(0.75, float(tracking_conf)),
            max_num_hands=max_num_hands,
        )

        # Filtros adaptativos dedicados por slot de mano ("Left_0", "Right_1", etc.)
        self._filtros: Dict[str, AdaptiveLandmarkFilter] = {}
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.v_threshold = v_threshold
        self.results: Any = None

    def reset_smoothing(self) -> None:
        """Reinicia el buffer de suavizado dinámico de todas las manos."""
        self._filtros.clear()

    def process(self, frame_bgr: np.ndarray) -> Any:
        """
        Procesa el fotograma con optimizaciones de rendimiento y filtrado adaptativo:
        1. Downscale ultra-rápido para inferencia si scale_factor < 1.0 (cv2.INTER_NEAREST).
        2. Flag writeable=False para pasar el buffer sin copias a la capa C++ de MediaPipe.
        3. Suavizado adaptativo dinámico in-place sobre los 21 landmarks de cada mano detectada.
        """
        h, w = frame_bgr.shape[:2]

        # 1. Downscale para la IA si la escala es menor a 1.0 (el frame original no se altera)
        if self.scale_factor < 1.0:
            sw = max(1, int(w * self.scale_factor))
            sh = max(1, int(h * self.scale_factor))
            img_ai = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_NEAREST)
        else:
            img_ai = frame_bgr

        # 2. Conversión BGR a RGB con paso por referencia (zero-copy flag)
        rgb_img = cv2.cvtColor(img_ai, cv2.COLOR_BGR2RGB)
        rgb_img.flags.writeable = False

        # Inferencia con MediaPipe Hands
        self.results = self.hands.process(rgb_img)
        rgb_img.flags.writeable = True

        # 3. Aplicar Filtro Adaptativo Dinámico sobre los landmarks detectados
        if self.results and self.results.multi_hand_landmarks:
            manos_activas = set()
            handedness_list = self.results.multi_handedness or []
            t_actual = time.monotonic()

            for i, hand_lms in enumerate(self.results.multi_hand_landmarks):
                # Generar ID de slot estable según clasificación ("Right_0", "Left_1", etc.)
                etiqueta = "Right"
                if i < len(handedness_list) and handedness_list[i].classification:
                    etiqueta = handedness_list[i].classification[0].label
                slot_id = f"{etiqueta}_{i}"
                manos_activas.add(slot_id)

                if slot_id not in self._filtros:
                    self._filtros[slot_id] = AdaptiveLandmarkFilter(
                        self.alpha_min, self.alpha_max, self.v_threshold
                    )

                # Extraer matriz normalizada [21, 3]
                coords_actuales = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
                    dtype=np.float32,
                )

                # Filtrar con velocidad adaptativa
                coords_filtradas = self._filtros[slot_id].filter(coords_actuales, t=t_actual)

                # Reasignar coordenadas suavizadas in-place a la estructura de MediaPipe
                for j, lm in enumerate(hand_lms.landmark):
                    lm.x = float(coords_filtradas[j, 0])
                    lm.y = float(coords_filtradas[j, 1])
                    lm.z = float(coords_filtradas[j, 2])

            # Purgar filtros de manos que ya salieron de escena
            for slot in list(self._filtros.keys()):
                if slot not in manos_activas:
                    del self._filtros[slot]
        else:
            self._filtros.clear()

        return self.results

    # ── Utilidades de Normalización y Escala Invariante ────────────────────────

    @staticmethod
    def get_palm_size(hand_landmarks: Any, width: Optional[int] = None, height: Optional[int] = None) -> float:
        """
        Calcula el tamaño de la palma en tiempo real como la distancia euclidiana
        entre la muñeca (landmark 0) y la base del dedo medio (landmark 9).
        Si width y height se proporcionan, devuelve la medida en píxeles.
        """
        lms = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks
        p0 = lms[0]
        p9 = lms[9]
        if width is not None and height is not None:
            x0, y0 = p0.x * width, p0.y * height
            x9, y9 = p9.x * width, p9.y * height
        else:
            x0, y0 = p0.x, p0.y
            x9, y9 = p9.x, p9.y
        d = float(np.hypot(x9 - x0, y9 - y0))
        return max(d, 1e-4)

    @staticmethod
    def get_normalized_distance(
        hand_landmarks: Any,
        idx1: int,
        idx2: int,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> float:
        """
        Calcula la distancia entre dos landmarks normalizada respecto al tamaño de la palma.
        El resultado es invariante a la distancia de la mano frente a la cámara.
        """
        lms = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks
        palm_size = HandTracker.get_palm_size(hand_landmarks, width, height)
        p1 = lms[idx1]
        p2 = lms[idx2]
        if width is not None and height is not None:
            x1, y1 = p1.x * width, p1.y * height
            x2, y2 = p2.x * width, p2.y * height
        else:
            x1, y1 = p1.x, p1.y
            x2, y2 = p2.x, p2.y
        dist = float(np.hypot(x2 - x1, y2 - y1))
        return dist / palm_size

    @staticmethod
    def is_pinch(hand_landmarks: Any, tip_thumb: int = 4, tip_index: int = 8, threshold: float = 0.30) -> bool:
        """Verifica si los dedos pulgar e índice están en posición de pinza (pinch)."""
        d_norm = HandTracker.get_normalized_distance(hand_landmarks, tip_thumb, tip_index)
        return d_norm < threshold

    def draw_landmarks(self, frame_bgr: np.ndarray, hand_landmarks: Any) -> None:
        """Dibuja conexiones y puntos de la mano sobre el frame original."""
        draw_hand_landmarks(frame_bgr, hand_landmarks)

    def get_pixel_landmarks(self, hand_landmarks: Any, width: int, height: int) -> np.ndarray:
        """Devuelve una matriz Nx2 con coordenadas enteras en píxeles."""
        lms = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks
        return np.array([[lm.x * width, lm.y * height] for lm in lms], dtype=np.float32)

    def close(self) -> None:
        """Libera recursos del detector y filtros."""
        self._filtros.clear()
        if self.hands:
            self.hands.close()
