
"""
Clasificador de señas del abecedario (A-Z + Ñ), números y gestos universales.
Basado en normalización euclidiana de landmarks y motor de reglas extensible.
"""

import numpy as np
from collections import deque, Counter
from typing import Dict, Any, Tuple, Optional
from config.gestures import CONFIG, DECLARATIVE_GESTURES


def _distancia_euclidiana(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return ((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2) ** 0.5


def letra_original_AF(hand_landmarks, w: int, h: int) -> str:
    """Lógica de respaldo para A-F normalizada por el tamaño de la palma (muñeca [0] a base del medio [9])."""
    lms = hand_landmarks.landmark
    wrist = (lms[0].x * w, lms[0].y * h)
    middle_mcp = (lms[9].x * w, lms[9].y * h)
    palm_size = max(_distancia_euclidiana(wrist, middle_mcp), 1.0)

    def pt(idx: int) -> Tuple[float, float]:
        return (lms[idx].x * w, lms[idx].y * h)

    def d_norm(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return _distancia_euclidiana(p1, p2) / palm_size

    def dy_norm(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return (p1[1] - p2[1]) / palm_size

    index_tip = pt(8)
    index_pip = pt(6)
    thumb_tip = pt(4)
    thumb_pip = pt(2)
    middle_tip = pt(12)
    middle_pip = pt(10)
    ring_tip = pt(16)
    ring_pip = pt(14)
    pinky_tip = pt(20)
    pinky_pip = pt(18)
    ring_pip2 = pt(5)

    letra = ""
    if (abs(dy_norm(thumb_tip, index_pip)) < 0.30 and abs(dy_norm(thumb_tip, middle_pip)) < 0.20
            and abs(dy_norm(thumb_tip, ring_pip)) < 0.20 and abs(dy_norm(thumb_tip, pinky_pip)) < 0.20):
        letra = "A"
    elif (dy_norm(index_pip, index_tip) > 0 and dy_norm(pinky_pip, pinky_tip) > 0
          and dy_norm(middle_pip, middle_tip) > 0 and dy_norm(ring_pip, ring_tip) > 0
          and dy_norm(middle_tip, ring_tip) < 0 and abs(dy_norm(thumb_tip, ring_pip2)) < 0.27):
        letra = "B"
    elif (abs(dy_norm(index_tip, thumb_tip)) < 2.40 and dy_norm(index_tip, middle_pip) < 0
          and dy_norm(index_tip, middle_tip) < 0 and dy_norm(index_tip, index_pip) > 0):
        letra = "C"
    elif (d_norm(thumb_tip, middle_tip) < 0.43
          and d_norm(thumb_tip, ring_tip) < 0.43
          and dy_norm(pinky_pip, pinky_tip) < 0 and dy_norm(index_pip, index_tip) > 0):
        letra = "D"
    elif (dy_norm(index_pip, index_tip) < 0 and dy_norm(pinky_pip, pinky_tip) < 0
          and dy_norm(middle_pip, middle_tip) < 0 and dy_norm(ring_pip, ring_tip) < 0
          and abs(dy_norm(index_tip, thumb_tip)) < 0.67
          and dy_norm(thumb_tip, index_tip) > 0 and dy_norm(thumb_tip, middle_tip) > 0
          and dy_norm(thumb_tip, ring_tip) > 0 and dy_norm(thumb_tip, pinky_tip) > 0):
        letra = "E"
    elif (dy_norm(pinky_pip, pinky_tip) > 0 and dy_norm(middle_pip, middle_tip) > 0
          and dy_norm(ring_pip, ring_tip) > 0 and dy_norm(index_pip, index_tip) < 0
          and abs(dy_norm(thumb_pip, thumb_tip)) > 0 and d_norm(index_tip, thumb_tip) < 0.43):
        letra = "F"
    return letra


class ClasificadorLetras:
    """
    Reconoce todo el alfabeto en señas (A-Z + Ñ), números y gestos especiales.
    Normaliza geométricamente para trabajar independientemente de la cercanía a la cámara.
    """

    def __init__(self):
        self.hist_idx = deque(maxlen=CONFIG["buffer_trayectoria"])
        self.hist_men = deque(maxlen=CONFIG["buffer_trayectoria"])
        self.hist_mano = deque(maxlen=CONFIG["buffer_trayectoria"])
        self.info: Dict[str, Any] = {}

    def reset(self):
        self.hist_idx.clear()
        self.hist_men.clear()
        self.hist_mano.clear()
        self.info.clear()

    def _mov_indice(self) -> Tuple[float, float, float]:
        if len(self.hist_idx) < 10:
            return 0.0, 0.0, 0.0
        a = np.array(self.hist_idx)
        recorrido = float(np.sum(np.linalg.norm(np.diff(a, axis=0), axis=1)))
        return recorrido, float(np.ptp(a[:, 0])), float(np.ptp(a[:, 1]))

    def _mov_horizontal_mano(self) -> bool:
        if len(self.hist_mano) < 10:
            return False
        a = np.array(self.hist_mano)
        return float(np.ptp(a[:, 0])) > CONFIG["mov_n"]

    def _mov_curva_menique(self) -> bool:
        """Detección del trazo en 'J' con el dedo meñique."""
        if len(self.hist_men) < 10:
            return False
        a = np.array(self.hist_men)
        recorrido = float(np.sum(np.linalg.norm(np.diff(a, axis=0), axis=1)))
        return recorrido > CONFIG["mov_jz"]

    def detectar(self, hand_landmarks, w: int, h: int, incluir_numeros: bool = False) -> str:
        C = CONFIG
        pts = np.array([[p.x * w, p.y * h] for p in hand_landmarks.landmark])

        # Tamaño de referencia: distancia muñeca (0) a base del medio (9)
        size = max(float(np.linalg.norm(pts[9] - pts[0])), 1.0)

        def d(i: int, j: int) -> float:
            return float(np.linalg.norm(pts[i] - pts[j])) / size

        # Registrar trayectoria normalizada
        self.hist_idx.append(pts[8] / size)
        self.hist_men.append(pts[20] / size)
        self.hist_mano.append(pts[9] / size)

        # Ratios de extensión de los 4 dedos: índice, medio, anular, meñique
        r = [d(0, t) / max(d(0, m), 1e-6) for t, m in ((8, 5), (12, 9), (16, 13), (20, 17))]
        ext = [x > C["ext"] for x in r]
        ext_rel = [x > C["ext_relaxed"] for x in r]

        # Estado del pulgar
        pulgar_abierto = d(4, 17) > C["pulgar_ext"]
        pulgar_arriba = (pts[4][1] < pts[3][1] < pts[2][1]) and abs(pts[4][0] - pts[2][0]) < abs(pts[4][1] - pts[2][1])
        pulgar_abajo = (pts[4][1] > pts[3][1] > pts[2][1])

        # Contacto de pinza
        pinza = d(4, 8) < C["pinza"]

        # Orientación global de la mano
        vx, vy = pts[9] - pts[0]
        if abs(vy) > abs(vx):
            orientacion = "ARRIBA" if vy < 0 else "ABAJO"
        else:
            orientacion = "LADO"

        # Guardar telemetría para depuración ('D')
        self.info = {
            "ext": [int(x) for x in ext],
            "ratios": [round(x, 2) for x in r],
            "pulgar": pulgar_abierto,
            "pinza": pinza,
            "orientacion": orientacion,
            "d_pulg_idx": round(d(4, 8), 2),
            "d_idx_med": round(d(8, 12), 2),
            "d_pulg_med": round(d(4, 12), 2)
        }

        # 1. Reglas principales de señas
        letra = self._evaluar_reglas(d, r, ext, ext_rel, pulgar_abierto, pulgar_arriba, pulgar_abajo, pinza, orientacion)

        # 2. Si no coincide con ninguna regla moderna, probar respaldo histórico A-F
        if not letra:
            letra = letra_original_AF(hand_landmarks, w, h)

        # 3. Opcional: chequeo de gestos declarativos / números si no se reconoció letra
        if not letra and incluir_numeros:
            letra = self._evaluar_declarativos(ext, pinza, orientacion, pulgar_abierto, pulgar_arriba, pulgar_abajo)

        return letra

    def _evaluar_reglas(self, d, r, ext, ext_rel, pulgar, pulgar_arr, pulgar_abj, pinza, o) -> str:
        C = CONFIG
        idx, med, ani, men = ext
        n_ext = sum(ext)

        # ========================================================
        # CASO 1: SOLO UN DEDO EXTENDIDO
        # ========================================================
        if idx and n_ext == 1:
            toca_medio = d(4, 12) < C["toca_medio"]
            if toca_medio and o != "ARRIBA":
                return "P"
            if o == "ABAJO":
                return "Q"
            if o == "LADO":
                return "G"
            if toca_medio:
                return "D"
            if pulgar:
                return "L"
            recorrido, xr, yr = self._mov_indice()
            if recorrido > C["mov_jz"]:
                return "Z" if xr > yr * 1.1 else "J"
            return "D" if d(4, 12) < 0.55 else "1"

        # Solo meñique extendido: 'I' o 'J' dinámico
        if men and not idx and not med and not ani:
            if self._mov_curva_menique():
                return "J"
            return "I"

        # ========================================================
        # CASO 2: DEDO EN GANCHO (X)
        # ========================================================
        if (not idx) and C["gancho_min"] < r[0] <= C["gancho_max"] and n_ext == 0 and o == "ARRIBA":
            if r[1] < 1.35 and r[2] < 1.35 and r[3] < 1.35:
                return "X"

        # ========================================================
        # CASO 3: ÍNDICE Y MEDIO EXTENDIDOS (2 DEDOS)
        # ========================================================
        if idx and med and not ani and not men:
            if o == "LADO":
                return "H"
            if o == "ABAJO":
                return "Ñ" if self._mov_horizontal_mano() else "N"
            sep = d(8, 12)
            if sep < C["juntos_R"]:
                return "R"
            if sep < C["juntos_U"]:
                return "U"
            if d(4, 10) < C["K_pulgar"] or d(4, 12) < C["K_pulgar"]:
                return "K"
            return "V"

        # ========================================================
        # CASO 4: TRES DEDOS EXTENDIDOS (M, W)
        # ========================================================
        if idx and med and ani and not men:
            return "M" if o == "ABAJO" else "W"

        # ========================================================
        # CASO 5: CUATRO O CINCO DEDOS (B, 4, 5)
        # ========================================================
        if n_ext == 4:
            if not pulgar:
                return "B"
            return "5"

        # ========================================================
        # CASO 6: COMBINACIONES ESPECIALES (Y, F, ROCK)
        # ========================================================
        # Y: pulgar y meñique extendidos ("shaka")
        if pulgar and men and not (idx or med or ani):
            return "Y"

        # F: pinza entre pulgar e índice + medio, anular y meñique arriba
        if pinza and med and ani and men:
            return "F"

        # ========================================================
        # CASO 7: PUÑO CERRADO O SIN DEDOS EXTENDIDOS (A, C, E, O, S, T)
        # ========================================================
        if n_ext == 0:
            if pinza:
                return "O"
            if C["C_min"] < d(4, 8) < C["C_max"] and min(r) > 1.10 and not pulgar:
                return "C"
            if pulgar and pulgar_arr and o == "ARRIBA":
                return "A"
            if d(4, 6) < C["T_pulgar"]:
                return "T"
            if d(4, 10) < C["S_pulgar"]:
                return "S"
            if d(4, 14) < C["E_pulgar"]:
                return "E"
            if pulgar:
                return "A"

        return ""

    def _evaluar_declarativos(self, ext, pinza, o, pulgar, pulgar_arr, pulgar_abj) -> str:
        """Compara contra el catálogo declarativo para gestos adicionales fácilmente configurables."""
        estados_dedos = [pulgar] + ext
        for nombre, reglas in DECLARATIVE_GESTURES.items():
            if "dedos" in reglas:
                coincide = True
                for i, requerido in enumerate(reglas["dedos"]):
                    if requerido is not None and requerido != estados_dedos[i]:
                        coincide = False
                        break
                if not coincide:
                    continue

            if "pinza" in reglas and reglas["pinza"] != pinza:
                continue

            if "orientacion" in reglas and reglas["orientacion"] != o:
                continue

            if reglas.get("pulgar_vertical"):
                if o == "ARRIBA" and not pulgar_arr:
                    continue
                if o == "ABAJO" and not pulgar_abj:
                    continue

            return nombre

        return ""


class EstabilizadorLetra:
    """
    Filtro de validación temporal (debouncing).
    Requiere que la mano mantenga una letra o gesto estable durante un mínimo
    de frames consecutivos (por defecto 10) antes de procesarlo.
    """

    def __init__(self, minimo_consecutivos: int = 10, **_kwargs):
        self.minimo_consecutivos = max(1, int(minimo_consecutivos))
        self._candidato: str = ""
        self._contador: int = 0

    def actualizar(self, letra: str) -> str:
        if not letra:
            self._candidato = ""
            self._contador = 0
            return ""

        if letra == self._candidato:
            self._contador += 1
        else:
            self._candidato = letra
            self._contador = 1

        if self._contador >= self.minimo_consecutivos:
            return self._candidato
        return ""

    def limpiar(self) -> None:
        self._candidato = ""
        self._contador = 0
