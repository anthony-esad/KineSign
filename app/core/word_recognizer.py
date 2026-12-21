"""
Reconocedor de palabras y frases en señas — versión BIMANUAL.

Analiza las dos manos a la vez (coordenadas relativas entre mano izquierda y derecha) y
combina:
  * Reglas de UNA mano (conteo de dedos + cinemática), como en la versión original.
  * Reglas COMPUESTAS de DOS manos (distancia entre palmas, cruce, una sobre otra,
    movimiento sincronizado). Tienen prioridad cuando ambas manos están visibles.

La extensión de dedos usa razones geométricas (invariantes a rotación y escala), con los
mismos umbrales de config.gestures.CONFIG que el clasificador de letras.

Calibración: todas las distancias entre manos se expresan en "tamaños de palma" (k), así
que no dependen de qué tan cerca estés de la cámara. Ajusta UMBRALES_BIMANUAL si hace falta.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from config.gestures import CONFIG
from config.settings import TTS_COOLDOWN_WORD

# ── Parámetros ────────────────────────────────────────────────────────────
UMBRAL_MOV = 0.09            # desplazamiento mínimo (fracción de imagen) para "movimiento"
RATIO_DIRECCION = 1.4        # |dx| > 1.4·|dy| → horizontal (y viceversa)
HIST_MAX, HIST_MIN = 12, 8
CONFIANZA_MIN = 0.80
CONFIRMACION_FRAMES = 10     # frames consecutivos con el mismo candidato antes de disparar

UMBRALES_BIMANUAL = {
    "palmas_juntas": 1.85,   # distancia entre palmas < 1.85·k  → palmas unidas / muy apegadas
    "brazos_abiertos": 3.0,  # distancia entre palmas > 3.0·k  → manos bien separadas
    "cruce_max": 2.4,        # distancia máx. entre palmas para el cruce de brazos
    "apoyo_dx": 1.45,        # desalineación horizontal máx. del puño sobre la palma
    "apoyo_dy": (0.15, 2.4), # rango vertical (puño por encima o apoyado en la palma)
}

# Lateralidad: MediaPipe asume imagen espejo (selfie). Como el frame se voltea antes de
# procesar, "Right" es tu mano derecha real. Si ves el cruce invertido, pon True.
INVERTIR_LATERALIDAD = False


# ── Estructuras ───────────────────────────────────────────────────────────
@dataclass
class _Mano:
    etiqueta: str
    dedos: List[bool]                 # [pulgar, índice, medio, anular, meñique]
    centro: np.ndarray                # centro de palma en píxeles
    centro_norm: Tuple[float, float]  # landmark 9 normalizado (para movimiento)
    tam: float                        # tamaño de palma en px (muñeca → nudillo medio)
    orient: str                       # ARRIBA | ABAJO | LADO
    pts_contacto: np.ndarray          # puntos clave [9x2] para detectar contacto cercano
    pulgar_arriba: bool = False
    pinza: bool = False
    mov: str = "ESTATICO"

    @property
    def n_dedos(self) -> int:
        return sum(self.dedos)

    @property
    def n_cuatro(self) -> int:        # sin contar el pulgar
        return sum(self.dedos[1:])

    @property
    def abierta(self) -> bool:
        return self.n_cuatro >= 4

    @property
    def puno(self) -> bool:
        return self.n_cuatro == 0


@dataclass(frozen=True)
class ResultadoGesto:
    nombre: Optional[str]             # gesto candidato actual (para mostrar en HUD)
    texto: Optional[str]
    confianza: float
    nuevo: bool                       # True solo cuando debe pronunciarse ahora
    compuesto: bool                   # True si proviene de una regla de dos manos
    n_manos: int
    dedos_por_mano: Dict[str, int] = field(default_factory=dict)


# ── Análisis de una mano ──────────────────────────────────────────────────
def _analizar(etiqueta: str, landmarks: Any, w: int, h: int) -> _Mano:
    pts = np.array([[p.x * w, p.y * h] for p in landmarks], dtype=np.float32)

    def d(i: int, j: int) -> float:
        return float(np.linalg.norm(pts[i] - pts[j]))

    tam = max(d(0, 9), 1.0)
    dedos = [d(4, 17) / tam > CONFIG["pulgar_ext"]]
    for punta, nudillo in ((8, 5), (12, 9), (16, 13), (20, 17)):
        dedos.append(d(0, punta) / max(d(0, nudillo), 1e-6) > CONFIG["ext"])

    vx, vy = pts[9] - pts[0]
    if abs(vy) > abs(vx):
        orient = "ARRIBA" if vy < 0 else "ABAJO"
    else:
        orient = "LADO"

    pulgar_arriba = (
        sum(dedos[1:]) == 0
        and dedos[0]
        and pts[4][1] < pts[3][1] < pts[2][1]
    )

    return _Mano(
        etiqueta=etiqueta,
        dedos=dedos,
        centro=pts[[0, 5, 9, 13, 17]].mean(axis=0),
        centro_norm=(float(landmarks[9].x), float(landmarks[9].y)),
        tam=tam,
        orient=orient,
        pts_contacto=pts[[0, 4, 5, 8, 9, 12, 13, 17, 20]],
        pulgar_arriba=pulgar_arriba,
        pinza=(d(4, 8) / tam < 0.48),
    )


def _movimiento(hist: Deque[Tuple[float, float]]) -> str:
    if len(hist) < HIST_MIN:
        return "ESTATICO"
    dx = hist[-1][0] - hist[0][0]
    dy = hist[-1][1] - hist[0][1]
    if abs(dx) > UMBRAL_MOV and abs(dx) > abs(dy) * RATIO_DIRECCION:
        return "HORIZONTAL"
    if abs(dy) > UMBRAL_MOV and abs(dy) > abs(dx) * RATIO_DIRECCION:
        return "VERTICAL"
    return "ESTATICO"


# ── Reglas de UNA mano ────────────────────────────────────────────────────
Candidato = Tuple[str, str, float]


def _gesto_una_mano(m: _Mano) -> Optional[Candidato]:
    total = m.n_dedos
    if total == 1 and m.dedos[1]:
        return "SÍ", "Sí", 0.93
    if total <= 2 and m.mov == "HORIZONTAL":
        return "NO", "No", 0.90
    if total <= 1 and m.mov == "ESTATICO":
        return "AYUDA", "Ayuda", 0.88
    if total == 3 and m.mov == "ESTATICO":
        return "BUENAS TARDES", "Buenas tardes", 0.85
    if total >= 4 and m.mov == "HORIZONTAL":
        return "HOLA", "Hola", 0.92
    if total >= 4 and m.mov == "VERTICAL":
        return "GRACIAS", "Gracias", 0.89
    if total >= 4 and m.mov == "ESTATICO":
        return "BUENOS DÍAS", "Buenos días", 0.86
    return None


# ── Reglas COMPUESTAS de DOS manos ────────────────────────────────────────
# Cada regla recibe (izq, der, k) con k = tamaño medio de palma en px.
def _dist(a: _Mano, b: _Mano) -> float:
    return float(np.linalg.norm(a.centro - b.centro))


def _dist_min(a: _Mano, b: _Mano) -> float:
    """Distancia mínima en píxeles entre los puntos clave de ambas manos."""
    diff = a.pts_contacto[:, None, :] - b.pts_contacto[None, :, :]
    return float(np.min(np.linalg.norm(diff, axis=-1)))


def _ayuda_apoyo(izq: _Mano, der: _Mano, k: float) -> bool:
    """Puño apoyado sobre la palma abierta de la otra mano."""
    for puno, palma in ((izq, der), (der, izq)):
        if puno.puno and palma.abierta and palma.orient in ("LADO", "ARRIBA"):
            dx = abs(puno.centro[0] - palma.centro[0]) / k
            dy = (palma.centro[1] - puno.centro[1]) / k      # puño por ENCIMA de la palma
            lo, hi = UMBRALES_BIMANUAL["apoyo_dy"]
            if (dx < UMBRALES_BIMANUAL["apoyo_dx"] and lo < dy < hi) or (
                _dist_min(puno, palma) < 0.75 * k and puno.centro[1] < palma.centro[1] + 0.3 * k
            ):
                return True
    return False


def _te_quiero(izq: _Mano, der: _Mano, k: float) -> bool:
    """Dos puños con los brazos cruzados sobre el pecho."""
    if not (izq.puno and der.puno):
        return False
    cruzados = der.centro[0] < izq.centro[0]      # la derecha quedó a la izquierda en pantalla
    if INVERTIR_LATERALIDAD:
        cruzados = not cruzados
    return cruzados and _dist(izq, der) < UMBRALES_BIMANUAL["cruce_max"] * k


def _ambas_abiertas(izq: _Mano, der: _Mano) -> bool:
    return izq.abierta and der.abierta


def _muchas_gracias(izq: _Mano, der: _Mano, k: float) -> bool:
    return _ambas_abiertas(izq, der) and izq.mov == "VERTICAL" and der.mov == "VERTICAL"


def _adios(izq: _Mano, der: _Mano, k: float) -> bool:
    return _ambas_abiertas(izq, der) and izq.mov == "HORIZONTAL" and der.mov == "HORIZONTAL"


def _por_favor(izq: _Mano, der: _Mano, k: float) -> bool:
    """Palmas juntas (plegaria), manos verticales o inclinadas y quietas."""
    en_contacto = (
        _dist(izq, der) < UMBRALES_BIMANUAL["palmas_juntas"] * k
        or _dist_min(izq, der) < 0.75 * k
    )
    return (_ambas_abiertas(izq, der)
            and izq.orient in ("ARRIBA", "LADO") and der.orient in ("ARRIBA", "LADO")
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and en_contacto)


def _esta_bien(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas con pulgar arriba y quietas."""
    return (izq.pulgar_arriba and der.pulgar_arriba
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _que_horario_tiene(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas con solo el dedo índice extendido (sin pulgar) y quietas."""
    idx_izq = not izq.dedos[0] and izq.dedos[1] and not (izq.dedos[2] or izq.dedos[3] or izq.dedos[4])
    idx_der = not der.dedos[0] and der.dedos[1] and not (der.dedos[2] or der.dedos[3] or der.dedos[4])
    return (idx_izq and idx_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _que_va_a_pagar(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas en 'L' (pulgar + índice) y quietas."""
    l_izq = izq.dedos[0] and izq.dedos[1] and not (izq.dedos[2] or izq.dedos[3] or izq.dedos[4])
    l_der = der.dedos[0] and der.dedos[1] and not (der.dedos[2] or der.dedos[3] or der.dedos[4])
    return (l_izq and l_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _abrir_cuenta(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas en 'Y' / shaka (pulgar + meñique) y quietas."""
    y_izq = izq.dedos[0] and not (izq.dedos[1] or izq.dedos[2] or izq.dedos[3]) and izq.dedos[4]
    y_der = der.dedos[0] and not (der.dedos[1] or der.dedos[2] or der.dedos[3]) and der.dedos[4]
    return (y_izq and y_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _donde_estudio(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas con solo el meñique extendido y quietas."""
    m_izq = not izq.dedos[0] and not (izq.dedos[1] or izq.dedos[2] or izq.dedos[3]) and izq.dedos[4]
    m_der = not der.dedos[0] and not (der.dedos[1] or der.dedos[2] or der.dedos[3]) and der.dedos[4]
    return (m_izq and m_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _quien_me_puede_ayudar(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas con índice + meñique ('Rock', sin pulgar) y quietas."""
    r_izq = not izq.dedos[0] and izq.dedos[1] and not (izq.dedos[2] or izq.dedos[3]) and izq.dedos[4]
    r_der = not der.dedos[0] and der.dedos[1] and not (der.dedos[2] or der.dedos[3]) and der.dedos[4]
    return (r_izq and r_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _mucho_gusto(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas en 'ILY' (pulgar + índice + meñique) y quietas."""
    i_izq = izq.dedos[0] and izq.dedos[1] and not (izq.dedos[2] or izq.dedos[3]) and izq.dedos[4]
    i_der = der.dedos[0] and der.dedos[1] and not (der.dedos[2] or der.dedos[3]) and der.dedos[4]
    return (i_izq and i_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _mi_nombre_es(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano en puño y la otra en 'V', separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        v_b = b.dedos[1] and b.dedos[2] and not (b.dedos[3] or b.dedos[4])
        if a.puno and not a.pulgar_arriba and v_b:
            return True
    return False


def _soy_de_ecuador(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano con solo índice (sin pulgar) y la otra abierta, separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        idx_a = not a.dedos[0] and a.dedos[1] and not (a.dedos[2] or a.dedos[3] or a.dedos[4])
        if idx_a and b.abierta:
            return True
    return False


def _encantado_de_conocerte(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano con pulgar arriba y la otra abierta, separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        if a.pulgar_arriba and b.abierta:
            return True
    return False


def _soy_estudiante(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano en 'L' (pulgar + índice) y la otra en 'V', separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        l_a = a.dedos[0] and a.dedos[1] and not (a.dedos[2] or a.dedos[3] or a.dedos[4])
        v_b = b.dedos[1] and b.dedos[2] and not (b.dedos[3] or b.dedos[4])
        if l_a and v_b:
            return True
    return False


def _tengo_veinte_anos(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano en puño y la otra con 3 dedos extendidos, separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        t_b = b.dedos[1] and b.dedos[2] and b.dedos[3] and not b.dedos[4]
        if a.puno and not a.pulgar_arriba and t_b:
            return True
    return False


def _vivo_en_riobamba(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano en 'L' (pulgar + índice) y la otra abierta, separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        l_a = a.dedos[0] and a.dedos[1] and not (a.dedos[2] or a.dedos[3] or a.dedos[4])
        if l_a and b.abierta:
            return True
    return False


def _estudio_ingenieria(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano con 3 dedos extendidos y la otra abierta, separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        t_a = a.dedos[1] and a.dedos[2] and a.dedos[3] and not a.dedos[4]
        if t_a and b.abierta:
            return True
    return False


def _me_gusta_aprender(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano en 'Y' (pulgar + meñique) y la otra abierta, separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        y_a = a.dedos[0] and not (a.dedos[1] or a.dedos[2] or a.dedos[3]) and a.dedos[4]
        if y_a and b.abierta:
            return True
    return False


def _trabajo_y_estudio(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano en 'OK' (pinza) y la otra en puño, separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        ok_a = a.pinza and a.dedos[2] and a.dedos[3] and a.dedos[4]
        if ok_a and b.puno and not b.pulgar_arriba:
            return True
    return False


def _hablo_lengua_de_senas(izq: _Mano, der: _Mano, k: float) -> bool:
    """Una mano en 'V' (índice + medio) y la otra abierta, separadas y quietas."""
    if _dist(izq, der) < 2.0 * k or izq.mov != "ESTATICO" or der.mov != "ESTATICO":
        return False
    for a, b in ((izq, der), (der, izq)):
        v_a = a.dedos[1] and a.dedos[2] and not (a.dedos[3] or a.dedos[4])
        if v_a and b.abierta:
            return True
    return False


def _banco(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas en gesto OK / pinza (pulgar-índice + 3 dedos) y quietas."""
    b_izq = izq.pinza and izq.dedos[2] and izq.dedos[3] and izq.dedos[4]
    b_der = der.pinza and der.dedos[2] and der.dedos[3] and der.dedos[4]
    return (b_izq and b_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _como_te_sientes(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas en 'V' (índice y medio extendidos) y quietas."""
    v_izq = izq.dedos[1] and izq.dedos[2] and not (izq.dedos[3] or izq.dedos[4])
    v_der = der.dedos[1] and der.dedos[2] and not (der.dedos[3] or der.dedos[4])
    return (v_izq and v_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _cuanto_dinero_necesita(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas manos separadas con 3 dedos extendidos (índice, medio y anular) y quietas."""
    t_izq = izq.dedos[1] and izq.dedos[2] and izq.dedos[3] and not izq.dedos[4]
    t_der = der.dedos[1] and der.dedos[2] and der.dedos[3] and not der.dedos[4]
    return (t_izq and t_der
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) >= 2.0 * k)


def _buenos_dias(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas palmas abiertas separadas, verticales hacia arriba y quietas."""
    return (_ambas_abiertas(izq, der)
            and izq.orient == "ARRIBA" and der.orient == "ARRIBA"
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and 2.1 * k <= _dist(izq, der) <= 4.8 * k)


def _bienvenido(izq: _Mano, der: _Mano, k: float) -> bool:
    """Ambas palmas abiertas, quietas y bien separadas (brazos abiertos)."""
    return (_ambas_abiertas(izq, der)
            and izq.mov == "ESTATICO" and der.mov == "ESTATICO"
            and _dist(izq, der) > 4.8 * k)


Regla = Callable[[_Mano, _Mano, float], bool]
# Orden = prioridad. Para añadir un gesto compuesto basta con agregar una fila.
REGLAS_BIMANUALES: List[Tuple[str, str, float, Regla]] = [
    ("AYUDA", "Ayuda", 0.92, _ayuda_apoyo),
    ("TE QUIERO", "Te quiero", 0.90, _te_quiero),
    ("MUCHAS GRACIAS", "Muchas gracias", 0.90, _muchas_gracias),
    ("ADIÓS", "Adiós", 0.90, _adios),
    ("POR FAVOR", "Por favor", 0.88, _por_favor),
    ("¿ESTÁ BIEN?", "¿Está bien?", 0.90, _esta_bien),
    ("¿QUÉ HORARIO TIENE?", "¿Qué horario tiene?", 0.90, _que_horario_tiene),
    ("¿QUÉ VA A PAGAR?", "¿Qué va a pagar?", 0.90, _que_va_a_pagar),
    ("ABRIR CUENTA", "Abrir cuenta", 0.90, _abrir_cuenta),
    ("¿DÓNDE ESTUDIÓ?", "¿Dónde estudió?", 0.89, _donde_estudio),
    ("¿QUIÉN ME PUEDE AYUDAR?", "¿Quién me puede ayudar?", 0.89, _quien_me_puede_ayudar),
    ("BANCO", "Banco", 0.89, _banco),
    ("MUCHO GUSTO", "Mucho gusto", 0.91, _mucho_gusto),
    ("MI NOMBRE ES", "Mi nombre es", 0.91, _mi_nombre_es),
    ("SOY DE ECUADOR", "Soy de Ecuador", 0.90, _soy_de_ecuador),
    ("ENCANTADO DE CONOCERTE", "Encantado de conocerte", 0.90, _encantado_de_conocerte),
    ("SOY ESTUDIANTE", "Soy estudiante", 0.90, _soy_estudiante),
    ("TENGO VEINTE AÑOS", "Tengo veinte años", 0.90, _tengo_veinte_anos),
    ("VIVO EN RIOBAMBA", "Vivo en Riobamba", 0.90, _vivo_en_riobamba),
    ("ESTUDIO INGENIERÍA", "Estudio ingeniería", 0.90, _estudio_ingenieria),
    ("ME GUSTA APRENDER", "Me gusta aprender", 0.90, _me_gusta_aprender),
    ("TRABAJO Y ESTUDIO", "Trabajo y estudio", 0.90, _trabajo_y_estudio),
    ("HABLO LENGUA DE SEÑAS", "Hablo lengua de señas", 0.90, _hablo_lengua_de_senas),
    ("¿CÓMO TE SIENTES?", "¿Cómo te sientes?", 0.90, _como_te_sientes),
    ("¿CUÁNTO DINERO NECESITA?", "¿Cuánto dinero necesita?", 0.89, _cuanto_dinero_necesita),
    ("BUENOS DÍAS", "Buenos días", 0.88, _buenos_dias),
    ("BIENVENIDO", "Bienvenido", 0.86, _bienvenido),
]


# ── Reconocedor ───────────────────────────────────────────────────────────
class ReconocedorPalabras:
    """
    Procesa TODAS las manos visibles en un solo paso por frame.

    procesar({"Left": hand_landmarks, "Right": hand_landmarks}, w, h) → ResultadoGesto
    """

    def __init__(self, cooldown: float = TTS_COOLDOWN_WORD,
                 confirmacion: int = CONFIRMACION_FRAMES,
                 mano_dominante: str = "Right") -> None:
        self.cooldown = cooldown
        self.confirmacion = max(1, confirmacion)
        self.mano_dominante = mano_dominante
        self._hist: Dict[str, Deque[Tuple[float, float]]] = {}
        self.reset()

    def reset(self) -> None:
        self._hist.clear()
        self._candidato: Optional[str] = None
        self._cand_n = 0
        self.ultima_palabra: Optional[str] = None
        self.tiempo_ultima = 0.0
        self._ultimas_manos: Dict[str, _Mano] = {}
        self._t_bimanual: float = 0.0

    # ── API ───────────────────────────────────────────────────────────
    def procesar(self, manos: Dict[str, Any], w: int, h: int) -> ResultadoGesto:
        analizadas: Dict[str, _Mano] = {}
        for etiqueta, hl in manos.items():
            lm = getattr(hl, "landmark", hl)
            m = _analizar(etiqueta, lm, w, h)
            hist = self._hist.setdefault(etiqueta, deque(maxlen=HIST_MAX))
            hist.append(m.centro_norm)
            m.mov = _movimiento(hist)
            analizadas[etiqueta] = m

        for etiqueta, hist in self._hist.items():     # mano que desaparece → historial limpio
            if etiqueta not in analizadas:
                hist.clear()

        ahora = time.time()
        if len(analizadas) >= 2 and "Left" in analizadas and "Right" in analizadas:
            self._ultimas_manos = dict(analizadas)
            self._t_bimanual = ahora
        elif len(analizadas) == 1 and (ahora - self._t_bimanual) <= 0.60 and len(self._ultimas_manos) >= 2:
            # Si las manos estaban muy juntas y una quedó ocluida por la otra, conservar su última postura
            izq_prev = self._ultimas_manos.get("Left")
            der_prev = self._ultimas_manos.get("Right")
            if izq_prev and der_prev:
                k_prev = max((izq_prev.tam + der_prev.tam) / 2.0, 1.0)
                if _dist(izq_prev, der_prev) <= 2.3 * k_prev:
                    for et, m_prev in self._ultimas_manos.items():
                        if et not in analizadas:
                            analizadas[et] = m_prev
        elif not analizadas:
            self._ultimas_manos.clear()

        candidato, compuesto = self._clasificar(analizadas)
        return self._confirmar(candidato, compuesto, analizadas)

    # ── Internos ──────────────────────────────────────────────────────
    def _clasificar(self, manos: Dict[str, _Mano]) -> Tuple[Optional[Candidato], bool]:
        if not manos:
            return None, False

        if len(manos) >= 2 and "Left" in manos and "Right" in manos:
            izq, der = manos["Left"], manos["Right"]
            k = max((izq.tam + der.tam) / 2.0, 1.0)
            for nombre, texto, conf, regla in REGLAS_BIMANUALES:
                if regla(izq, der, k):
                    return (nombre, texto, conf), True
            # Sin gesto compuesto: solo cuenta la mano dominante (la otra está en reposo).
            principal = manos.get(self.mano_dominante) or izq
            return _gesto_una_mano(principal), False

        return _gesto_una_mano(next(iter(manos.values()))), False

    def _confirmar(self, cand: Optional[Candidato], compuesto: bool,
                   manos: Dict[str, _Mano]) -> ResultadoGesto:
        dedos = {e: m.n_dedos for e, m in manos.items()}
        if cand is None or cand[2] < CONFIANZA_MIN:
            self._candidato, self._cand_n = None, 0
            return ResultadoGesto(None, None, 0.0, False, False, len(manos), dedos)

        nombre, texto, conf = cand
        if nombre == self._candidato:
            self._cand_n += 1
        else:
            self._candidato, self._cand_n = nombre, 1

        nuevo = False
        if self._cand_n >= self.confirmacion:
            ahora = time.time()
            if nombre != self.ultima_palabra or (ahora - self.tiempo_ultima) > self.cooldown:
                self.ultima_palabra = nombre
                self.tiempo_ultima = ahora
                nuevo = True

        return ResultadoGesto(nombre, texto, conf, nuevo, compuesto, len(manos), dedos)
