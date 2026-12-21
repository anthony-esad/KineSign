"""
Geometría espacial para MediaPipe Hands (módulo puro: solo numpy, sin OpenCV/MediaPipe).

Convierte landmarks (x, y normalizados + z relativa) en puntos 3D métricos mediante un
modelo de cámara pinhole, y calcula medidas de figuras geométricas definidas por dos
puntos (las puntas de los dedos índice de ambas manos).

Convenciones
------------
- Sistema de cámara: X → derecha, Y → abajo, Z → hacia el frente (profundidad), en metros.
- landmark.z de MediaPipe: profundidad relativa a la muñeca de ESA mano, con la misma escala
  que x (fracción del ancho de imagen). Valores negativos = más cerca de la cámara.
- La profundidad absoluta de cada mano se estima por semejanza de triángulos usando el
  tamaño real de la palma (muñeca → base del dedo medio, ~9.5 cm): Z = f · L_real / L_px.

Limitaciones (importante)
-------------------------
Una sola cámara RGB no mide profundidad real: las magnitudes son estimaciones. La precisión
depende de PALMA_REAL_M (tamaño real de tu mano) y FOV_H_DEG (campo de visión de tu webcam).
Calíbralos una vez comparando con una regla.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Sequence

import numpy as np

# ── Parámetros de calibración ─────────────────────────────────────────────
PALMA_REAL_M: float = 0.095   # distancia real muñeca(0) → base dedo medio(9), en metros
FOV_H_DEG: float = 65.0       # campo de visión horizontal típico de una webcam
Z_MIN_M: float = 0.05         # límite inferior de profundidad (evita divisiones absurdas)


@dataclass(frozen=True)
class ModeloCamara:
    """Modelo pinhole simple a partir de resolución y FOV horizontal."""
    ancho: int
    alto: int
    fov_h_deg: float = FOV_H_DEG
    palma_real_m: float = PALMA_REAL_M

    @property
    def focal_px(self) -> float:
        return (self.ancho / 2.0) / math.tan(math.radians(self.fov_h_deg) / 2.0)


@dataclass(frozen=True)
class EscalaMano:
    z_m: float        # profundidad estimada de la palma respecto a la cámara (m)
    m_por_px: float   # metros por píxel a esa profundidad


def escala_mano(landmarks: Sequence[Any], cam: ModeloCamara) -> EscalaMano:
    """Estima profundidad y escala métrica de una mano usando su tamaño aparente."""
    p0, p9 = landmarks[0], landmarks[9]
    dx = (p9.x - p0.x) * cam.ancho
    dy = (p9.y - p0.y) * cam.alto
    dz = (p9.z - p0.z) * cam.ancho            # z comparte escala con x
    palma_px = max(math.sqrt(dx * dx + dy * dy + dz * dz), 1.0)
    m_por_px = cam.palma_real_m / palma_px
    return EscalaMano(z_m=cam.focal_px * m_por_px, m_por_px=m_por_px)


def punto_3d(lm: Any, cam: ModeloCamara, escala: EscalaMano) -> np.ndarray:
    """Retro-proyecta un landmark a coordenadas 3D métricas de cámara (X, Y, Z)."""
    u = lm.x * cam.ancho
    v = lm.y * cam.alto
    z = max(escala.z_m + lm.z * cam.ancho * escala.m_por_px, Z_MIN_M)
    f = cam.focal_px
    return np.array([(u - cam.ancho / 2.0) * z / f,
                     (v - cam.alto / 2.0) * z / f,
                     z], dtype=np.float64)


# ── Medidas del segmento entre dos puntos ─────────────────────────────────
@dataclass(frozen=True)
class Segmento:
    distancia_3d_m: float
    distancia_plano_m: float     # componente en el plano de imagen (XY)
    delta_z_m: float             # Z_B - Z_A (positivo: B más lejos que A)
    roll_deg: float              # inclinación en el plano de la pantalla vs. horizontal
    pitch_deg: float             # inclinación en profundidad vs. plano de imagen
    profundidad_media_m: float


def medir_segmento(a: np.ndarray, b: np.ndarray) -> Segmento:
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    plano = math.hypot(d[0], d[1])
    return Segmento(
        distancia_3d_m=float(np.linalg.norm(d)),
        distancia_plano_m=plano,
        delta_z_m=float(d[2]),
        roll_deg=math.degrees(math.atan2(-d[1], d[0])),   # Y de imagen crece hacia abajo
        pitch_deg=math.degrees(math.atan2(d[2], plano)),
        profundidad_media_m=float((a[2] + b[2]) / 2.0),
    )


# ── Figuras ───────────────────────────────────────────────────────────────
class TipoFigura(Enum):
    CUADRADO = "Cuadrado"
    CIRCULO = "Circulo"
    TRIANGULO = "Triangulo"
    LINEA = "Linea"

    def siguiente(self) -> "TipoFigura":
        orden = list(TipoFigura)
        return orden[(orden.index(self) + 1) % len(orden)]


def area_perimetro(tipo: TipoFigura, d: float) -> tuple[float, float]:
    """
    Área y perímetro de la figura definida por el parámetro d:
      CUADRADO  : d = diagonal      → lado = d/√2
      CIRCULO   : d = diámetro
      TRIANGULO : d = base (equilátero)
      LINEA     : d = longitud
    """
    if tipo is TipoFigura.CUADRADO:
        return d * d / 2.0, 2.0 * math.sqrt(2.0) * d
    if tipo is TipoFigura.CIRCULO:
        r = d / 2.0
        return math.pi * r * r, 2.0 * math.pi * r
    if tipo is TipoFigura.TRIANGULO:
        return math.sqrt(3.0) / 4.0 * d * d, 3.0 * d
    return 0.0, d


@dataclass(frozen=True)
class MedidasFigura:
    tipo: TipoFigura
    segmento: Segmento
    perimetro_3d_m: float
    area_3d_m2: float            # usa la distancia 3D real (incluye profundidad Z)
    area_proyectada_m2: float    # usa solo la componente XY (lo que "ve" la pantalla)


def calcular_figura(tipo: TipoFigura, a3: np.ndarray, b3: np.ndarray) -> MedidasFigura:
    seg = medir_segmento(a3, b3)
    area3, per3 = area_perimetro(tipo, seg.distancia_3d_m)
    area_xy, _ = area_perimetro(tipo, seg.distancia_plano_m)
    return MedidasFigura(tipo, seg, per3, area3, area_xy)


@dataclass(frozen=True)
class Figura2D:
    """Geometría en píxeles para dibujar. Polígonos usan `puntos`; el círculo usa centro/radio."""
    tipo: TipoFigura
    puntos: np.ndarray
    centro: np.ndarray
    radio: float = 0.0


def construir_figura_2d(tipo: TipoFigura, a_px, b_px) -> Figura2D:
    a = np.asarray(a_px, dtype=np.float64)
    b = np.asarray(b_px, dtype=np.float64)
    m = (a + b) / 2.0
    v = b - a
    perp = np.array([-v[1], v[0]])                 # v rotado 90°, misma longitud

    if tipo is TipoFigura.CUADRADO:                # a y b = esquinas opuestas
        h = perp / 2.0
        return Figura2D(tipo, np.array([a, m + h, b, m - h]), m)
    if tipo is TipoFigura.CIRCULO:                 # a y b = extremos del diámetro
        return Figura2D(tipo, np.array([a, b]), m, float(np.linalg.norm(v)) / 2.0)
    if tipo is TipoFigura.TRIANGULO:               # base a-b, vértice hacia arriba en pantalla
        apice = m - perp * (math.sqrt(3.0) / 2.0)
        return Figura2D(tipo, np.array([a, b, apice]), (a + b + apice) / 3.0)
    return Figura2D(tipo, np.array([a, b]), m)


# ── Suavizado ─────────────────────────────────────────────────────────────
class SuavizadorEMA:
    """Media móvil exponencial para vectores; reduce el jitter de los landmarks."""

    def __init__(self, alpha: float = 0.4) -> None:
        self.alpha = alpha
        self._est: Optional[np.ndarray] = None

    def __call__(self, valor) -> np.ndarray:
        v = np.asarray(valor, dtype=np.float64)
        self._est = v if self._est is None else self._est * (1.0 - self.alpha) + v * self.alpha
        return self._est.copy()

    def reset(self) -> None:
        self._est = None
