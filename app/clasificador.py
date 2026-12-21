"""
clasificador.py - Detección y clasificación de letras (A-Z + Ñ) para SIGNA.

SOLO LÓGICA: recibe los puntos de la mano de MediaPipe y devuelve una letra.
No abre cámara, ventanas ni interfaz (eso lo hacen main.py y senavoz.py).
Dependencias: numpy (no usa cv2, mediapipe ni tkinter).

Uso desde main.py / senavoz.py (igual que antes):
    clasificador = ClasificadorLetras()
    letra = clasificador.detectar(puntos_mano, ancho, alto)   # "A".."Z", "Ñ" o ""
    clasificador.reiniciar()                                  # cuando no hay mano
    estabilizador = EstabilizadorLetra(7, 5)
    letra_estable = estabilizador.actualizar(letra)
"""

import math
import time
from collections import Counter, deque

import numpy as np


 
#              CONFIGURACIÓN / CALIBRACIÓN DE SEÑAS
 
# Las distancias están normalizadas por el tamaño de la mano (muñeca -> nudillo
# del dedo medio), así funcionan igual cerca o lejos de la cámara. Los tiempos
# están en segundos (no dependen de los FPS de la cámara).
CONFIGURACION = {
    # ---- Postura de los dedos
    "extension": 1.60,         # razón (punta/nudillo) desde la muñeca para considerar un dedo extendido
    "histeresis_extension": 0.15,  # un dedo extendido deja de serlo por debajo de extension - este valor
    "gancho_min": 1.20,        # dedo "en gancho" (X): entre gancho_min y extension
    "pulgar_abierto": 1.15,    # distancia pulgar-meñique para considerar el pulgar abierto
    "pinza": 0.30,             # pulgar e índice juntos
    "toca_medio": 0.45,        # pulgar toca al dedo medio (D, P)
    "juntos_R": 0.20,          # índice y medio cruzados/pegados (R)
    "juntos_U": 0.45,          # índice y medio juntos (U); más separados = V
    "pulgar_K": 0.50,          # pulgar cerca del medio (K)
    "C_min": 0.40,             # apertura mínima pulgar-índice para C
    "C_max": 1.20,             # apertura máxima pulgar-índice para C
    "pulgar_T": 0.30,          # pulgar cerca del índice (T)
    "pulgar_S": 0.45,          # pulgar cerca del medio (S)
    "pulgar_E": 0.50,          # pulgar cerca del anular (E)

    # ---- Orientación de la mano (ángulo entre muñeca->nudillo medio y "arriba")
    "angulo_vertical": 45,     # hasta este ángulo la mano está ARRIBA
    "angulo_abajo": 50,        # a partir de 180 - este ángulo la mano está ABAJO
    "histeresis_angulo": 12,   # grados extra para SALIR de ARRIBA/ABAJO (evita parpadeo)

    # ---- M, N, Ñ (mano hacia abajo)
    "juntos_N": 0.55,          # índice y medio juntos para N/Ñ
    "juntos_M": 0.60,          # índice, medio y anular juntos para M
    "pulgar_MN_max": 1.35,     # distancia pulgar-nudillo del meñique máxima (pulgar recogido)
    "movimiento_enie": 1.0,    # desplazamiento horizontal de la mano para Ñ
    "enie_zona_dudosa": 0.5,   # fracción de movimiento_enie en la que no se decide N ni Ñ

    # ---- Movimiento en general (I/J, D/Z)
    "espera_estatica": 0.35,   # s quieta la postura antes de confirmar I o D (0 = desactivar)
    "quieto_max": 0.30,        # recorrido máximo (tamaños de mano) para considerar "quieto"
    "ventana_movimiento": 0.40,  # s que se miran para saber si el dedo se está moviendo
    "movimiento_activo": 0.60, # recorrido mínimo en esa ventana para considerar trazo en curso
    "retencion_gesto": 1.0,    # s que se mantiene J o Z tras reconocerse (para el estabilizador)

    # ---- J (punta del meñique: baja y hace el gancho)
    "j_duracion_min": 0.40,
    "j_duracion_max": 2.50,
    "j_fraccion_postura": 0.70,  # fracción de fotogramas con la postura de I durante el trazo
    "j_bajada_min": 0.80,      # bajada vertical mínima
    "j_desvio_max": 0.70,      # desvío lateral máximo de la bajada (fracción de la bajada)
    "j_gancho_min": 0.35,      # recorrido lateral mínimo del gancho
    "j_subida_min": 0.15,      # lo que sube la punta al cerrar el gancho
    "j_sentido": 0,            # 0 = gancho a cualquier lado, 1 = derecha, -1 = izquierda (imagen mostrada)

    # ---- Z (punta del índice: trazo, diagonal, trazo)
    "z_duracion_min": 0.50,
    "z_duracion_max": 3.00,
    "z_fraccion_postura": 0.70,  # fracción de fotogramas con solo el índice extendido
    "z_ancho_min": 1.00,       # ancho mínimo de la Z
    "z_alto_min": 0.80,        # alto mínimo de la Z
    "z_tolerancia": 0.18,      # simplificación de la trayectoria (fracción del tamaño de la Z)
    "z_trazo_min": 0.55,       # cada trazo horizontal cubre al menos esta fracción del ancho
    "z_pendiente_horizontal": 0.60,  # |dy| / |dx| máxima de los trazos horizontales
    "z_diagonal_min": 0.50,    # la diagonal cubre al menos esta fracción del alto y del ancho
    "z_sentido": 0,            # 0 = ambos, 1 = izq->der, -1 = der->izq (imagen mostrada)
}

LETRAS_ALFABETO = list("ABCDEFGHIJKLMNÑOPQRSTUVWXYZ")

# Muestras que se guardan de cada trayectoria (3 s aprox. a 30 FPS)
MAX_MUESTRAS_TRAYECTORIA = 90

# Números de los 21 puntos de la mano que da MediaPipe
MUNECA = 0
PULGAR_NUDILLO = 2
PULGAR_ARTICULACION = 3
PULGAR_PUNTA = 4
INDICE_NUDILLO = 5
INDICE_ARTICULACION = 6
INDICE_PUNTA = 8
MEDIO_NUDILLO = 9
MEDIO_ARTICULACION = 10
MEDIO_PUNTA = 12
ANULAR_NUDILLO = 13
ANULAR_ARTICULACION = 14
ANULAR_PUNTA = 16
MENIQUE_NUDILLO = 17
MENIQUE_ARTICULACION = 18
MENIQUE_PUNTA = 20

# (punta, nudillo) de índice, medio, anular y meñique
PARES_PUNTA_NUDILLO = (
    (INDICE_PUNTA, INDICE_NUDILLO),
    (MEDIO_PUNTA, MEDIO_NUDILLO),
    (ANULAR_PUNTA, ANULAR_NUDILLO),
    (MENIQUE_PUNTA, MENIQUE_NUDILLO),
)


 
#                 GEOMETRÍA DE TRAYECTORIAS
 

def _extension_maxima(puntos):
    """Mayor rango (en x o y) que recorre un conjunto de puntos."""
    return float(max(np.ptp(puntos[:, 0]), np.ptp(puntos[:, 1])))


def _suavizar_trayectoria(puntos):
    """Media móvil de 3 puntos (conserva la cantidad de puntos)."""
    if len(puntos) < 3:
        return puntos
    nucleo = np.ones(3) / 3.0
    x = np.convolve(np.pad(puntos[:, 0], 1, mode="edge"), nucleo, mode="valid")
    y = np.convolve(np.pad(puntos[:, 1], 1, mode="edge"), nucleo, mode="valid")
    return np.column_stack((x, y))


def _simplificar_trayectoria(puntos, tolerancia):
    """Ramer-Douglas-Peucker: deja solo los vértices donde la trayectoria cambia de dirección."""
    mantener = {0, len(puntos) - 1}
    pila = [(0, len(puntos) - 1)]
    while pila:
        inicio, fin = pila.pop()
        if fin <= inicio + 1:
            continue
        a, b = puntos[inicio], puntos[fin]
        recta = b - a
        largo = float(np.linalg.norm(recta))
        intermedios = puntos[inicio + 1:fin]
        if largo < 1e-9:
            distancias = np.linalg.norm(intermedios - a, axis=1)
        else:
            distancias = np.abs(recta[0] * (intermedios[:, 1] - a[1])
                                - recta[1] * (intermedios[:, 0] - a[0])) / largo
        mas_lejano = int(np.argmax(distancias))
        if distancias[mas_lejano] > tolerancia:
            indice = inicio + 1 + mas_lejano
            mantener.add(indice)
            pila.extend([(inicio, indice), (indice, fin)])
    return puntos[sorted(mantener)]


def _fusionar_vertices_cortos(vertices, largo_minimo, vertices_objetivo):
    """Quita vértices de tramos muy cortos (ruido) mientras haya más de los esperados."""
    vertices = list(vertices)
    while len(vertices) > vertices_objetivo:
        largos = [float(np.linalg.norm(vertices[i + 1] - vertices[i])) for i in range(len(vertices) - 1)]
        tramo_corto = int(np.argmin(largos))
        if largos[tramo_corto] >= largo_minimo:
            break
        quitar = tramo_corto + 1 if tramo_corto + 1 < len(vertices) - 1 else tramo_corto
        del vertices[quitar]
    return vertices


 
#              CLASIFICADOR DE LETRAS (A-Z + Ñ)
 

def letra_original_AF(puntos_mano, ancho, alto):
    """Lógica ORIGINAL de tu proyecto para A-F (sin cambios). Se usa como respaldo."""
    def distancia_euclidiana(punto_a, punto_b):
        return ((punto_b[0] - punto_a[0]) ** 2 + (punto_b[1] - punto_a[1]) ** 2) ** 0.5

    def punto_en_pixeles(numero_punto):
        punto = puntos_mano.landmark[numero_punto]
        return (int(punto.x * ancho), int(punto.y * alto))

    punta_indice = punto_en_pixeles(INDICE_PUNTA)
    articulacion_indice = punto_en_pixeles(INDICE_ARTICULACION)
    punta_pulgar = punto_en_pixeles(PULGAR_PUNTA)
    nudillo_pulgar = punto_en_pixeles(PULGAR_NUDILLO)
    punta_medio = punto_en_pixeles(MEDIO_PUNTA)
    articulacion_medio = punto_en_pixeles(MEDIO_ARTICULACION)
    punta_anular = punto_en_pixeles(ANULAR_PUNTA)
    articulacion_anular = punto_en_pixeles(ANULAR_ARTICULACION)
    punta_menique = punto_en_pixeles(MENIQUE_PUNTA)
    articulacion_menique = punto_en_pixeles(MENIQUE_ARTICULACION)
    nudillo_indice = punto_en_pixeles(INDICE_NUDILLO)

    letra = ""
    if abs(punta_pulgar[1] - articulacion_indice[1]) < 45 and abs(punta_pulgar[1] - articulacion_medio[1]) < 30 \
       and abs(punta_pulgar[1] - articulacion_anular[1]) < 30 and abs(punta_pulgar[1] - articulacion_menique[1]) < 30:
        letra = "A"
    elif articulacion_indice[1] - punta_indice[1] > 0 and articulacion_menique[1] - punta_menique[1] > 0 \
         and articulacion_medio[1] - punta_medio[1] > 0 and articulacion_anular[1] - punta_anular[1] > 0 \
         and punta_medio[1] - punta_anular[1] < 0 and abs(punta_pulgar[1] - nudillo_indice[1]) < 40:
        letra = "B"
    elif abs(punta_indice[1] - punta_pulgar[1]) < 360 and punta_indice[1] - articulacion_medio[1] < 0 \
         and punta_indice[1] - punta_medio[1] < 0 and punta_indice[1] - articulacion_indice[1] > 0:
        letra = "C"
    elif distancia_euclidiana(punta_pulgar, punta_medio) < 65 \
         and distancia_euclidiana(punta_pulgar, punta_anular) < 65 \
         and articulacion_menique[1] - punta_menique[1] < 0 and articulacion_indice[1] - punta_indice[1] > 0:
        letra = "D"
    elif articulacion_indice[1] - punta_indice[1] < 0 and articulacion_menique[1] - punta_menique[1] < 0 \
         and articulacion_medio[1] - punta_medio[1] < 0 and articulacion_anular[1] - punta_anular[1] < 0 \
         and abs(punta_indice[1] - punta_pulgar[1]) < 100 \
         and punta_pulgar[1] - punta_indice[1] > 0 and punta_pulgar[1] - punta_medio[1] > 0 \
         and punta_pulgar[1] - punta_anular[1] > 0 and punta_pulgar[1] - punta_menique[1] > 0:
        letra = "E"
    elif articulacion_menique[1] - punta_menique[1] > 0 and articulacion_medio[1] - punta_medio[1] > 0 \
         and articulacion_anular[1] - punta_anular[1] > 0 and articulacion_indice[1] - punta_indice[1] < 0 \
         and abs(nudillo_pulgar[1] - punta_pulgar[1]) > 0 and distancia_euclidiana(punta_indice, punta_pulgar) < 65:
        letra = "F"
    return letra


class ClasificadorLetras:
    """Reconoce A-Z + Ñ. Primero reglas basadas en la forma de la mano y,
    si ninguna coincide, usa las reglas originales A-F.

    Postura + movimiento:
      - I (meñique quieto) y J (el meñique dibuja el trazo).
      - D (índice quieto) y Z (el índice dibuja el trazo).
    Mano hacia abajo: M (tres dedos) y N (dos dedos); Ñ = N con movimiento lateral.
    """

    def __init__(self):
        # Trayectorias: cada muestra es (tiempo, x, y, en_postura), con x e y en tamaños de mano
        self.historial_indice = deque(maxlen=MAX_MUESTRAS_TRAYECTORIA)
        self.historial_menique = deque(maxlen=MAX_MUESTRAS_TRAYECTORIA)
        self.historial_mano = deque(maxlen=20)
        self.datos_depuracion = {}
        self._dedos_previos = [False] * 4
        self._orientacion_previa = "ARRIBA"
        self._gesto_retenido = None   # (letra, instante_fin) de la última J o Z reconocida
        self._suprimir_respaldo = False        # True si no se deben usar las reglas de respaldo A-F

    def reiniciar(self):
        self.historial_indice.clear()
        self.historial_menique.clear()
        self.historial_mano.clear()
        self.datos_depuracion = {}
        self._dedos_previos = [False] * 4
        self._orientacion_previa = "ARRIBA"
        self._gesto_retenido = None
        self._suprimir_respaldo = False

    # ------------------------------------------------------------
    #   Utilidades de movimiento
    # ------------------------------------------------------------
    def _desplazamiento_horizontal_mano(self):
        if len(self.historial_mano) < 12:
            return 0.0
        posiciones = np.array(self.historial_mano)
        return float(np.ptp(posiciones[:, 0]))

    def _mano_se_mueve_horizontal(self):
        return self._desplazamiento_horizontal_mano() > CONFIGURACION["movimiento_enie"]

    @staticmethod
    def _puntos_de(muestras):
        return np.array([[muestra[1], muestra[2]] for muestra in muestras])

    def _quieto(self, historial, instante):
        """True si la postura lleva 'espera_estatica' segundos sin moverse (ignora temblores)."""
        espera = CONFIGURACION["espera_estatica"]
        if espera <= 0:
            return True
        if not historial or historial[0][0] > instante - espera * 0.9:
            return False  # todavía no hay suficiente historia
        ventana = [m for m in historial if instante - m[0] <= espera]
        if len(ventana) < 3 or not all(m[3] for m in ventana):
            return False
        return _extension_maxima(self._puntos_de(ventana)) <= CONFIGURACION["quieto_max"]

    def _en_movimiento(self, historial, instante):
        """True si la punta del dedo recorrió bastante en los últimos instantes (trazo en curso)."""
        ventana = [m for m in historial if instante - m[0] <= CONFIGURACION["ventana_movimiento"]]
        if len(ventana) < 4:
            return False
        return _extension_maxima(self._puntos_de(ventana)) > CONFIGURACION["movimiento_activo"]

    def _buscar_trayectoria(self, historial, instante, prefijo, extension_minima, es_valida):
        """Prueba varias ventanas de tiempo (que terminan ahora) hasta que una cumpla la forma."""
        config = CONFIGURACION
        muestras = [m for m in historial if instante - m[0] <= config[prefijo + "_duracion_max"]]
        minimo_muestras = 8
        if len(muestras) < minimo_muestras:
            return False
        puntos = self._puntos_de(muestras)
        if _extension_maxima(puntos) < extension_minima:  # filtro rápido: temblores y gestos mínimos
            return False
        tiempos = np.array([m[0] for m in muestras])
        en_postura = np.array([m[3] for m in muestras], dtype=float)
        paso = max(2, len(muestras) // 12)
        for inicio in range(0, len(muestras) - minimo_muestras + 1, paso):
            if tiempos[-1] - tiempos[inicio] < config[prefijo + "_duracion_min"]:
                break
            if en_postura[inicio:].mean() < config[prefijo + "_fraccion_postura"]:
                continue
            if es_valida(puntos[inicio:]):
                return True
        return False

    def _sin_decidir(self):
        """Postura sin letra definida: se devuelve "" y NO se usan las reglas de respaldo A-F
        (que dependen de la imagen y dan letras falsas con la mano girada o en movimiento)."""
        self._suprimir_respaldo = True
        return ""

    def _confirmar_gesto(self, letra, instante):
        """Mantiene la letra un momento (para que el estabilizador la confirme) y limpia los trazos."""
        self._gesto_retenido = (letra, instante + CONFIGURACION["retencion_gesto"])
        self.historial_indice.clear()
        self.historial_menique.clear()
        return letra

    # ------------------------------------------------------------
    #   J: trayectoria de la punta del meñique
    # ------------------------------------------------------------
    def _detectar_j(self, instante):
        return self._buscar_trayectoria(self.historial_menique, instante, "j",
                                        CONFIGURACION["j_bajada_min"], self._es_trayectoria_j)

    @staticmethod
    def _es_trayectoria_j(puntos):
        """Bajada casi vertical y luego un gancho lateral que sube un poco (forma de J)."""
        config = CONFIGURACION
        p = _suavizar_trayectoria(puntos)
        indice_bajo = int(np.argmax(p[:, 1]))          # punto más bajo (y crece hacia abajo)
        if indice_bajo < 3 or len(p) - 1 - indice_bajo < 3:
            return False                                # falta la bajada o falta el gancho
        inicio, bajo, fin = p[0], p[indice_bajo], p[-1]

        bajada = bajo[1] - inicio[1]
        if bajada < config["j_bajada_min"]:
            return False
        if abs(bajo[0] - inicio[0]) > config["j_desvio_max"] * bajada:
            return False                                # la bajada no es casi vertical
        recorrido = float(np.sum(np.linalg.norm(np.diff(p[:indice_bajo + 1], axis=0), axis=1)))
        if recorrido > 1.5 * float(np.linalg.norm(bajo - inicio)):
            return False                                # bajada muy enredada

        gancho = fin[0] - bajo[0]
        subida = bajo[1] - fin[1]
        if abs(gancho) < config["j_gancho_min"] or subida < config["j_subida_min"]:
            return False
        if config["j_sentido"] and np.sign(gancho) != config["j_sentido"]:
            return False
        pasos = np.diff(p[indice_bajo:, 0]) * np.sign(gancho)
        return float(np.mean(pasos >= -0.01)) >= 0.8    # el gancho avanza hacia un solo lado

    # ------------------------------------------------------------
    #   Z: trayectoria de la punta del índice
    # ------------------------------------------------------------
    def _detectar_z(self, instante):
        return self._buscar_trayectoria(self.historial_indice, instante, "z",
                                        CONFIGURACION["z_alto_min"], self._es_trayectoria_z)

    @staticmethod
    def _es_trayectoria_z(puntos):
        """Tres trazos: horizontal, diagonal hacia abajo en sentido contrario, horizontal como el primero."""
        config = CONFIGURACION
        p = _suavizar_trayectoria(puntos)
        ancho, alto = float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1]))
        if ancho < config["z_ancho_min"] or alto < config["z_alto_min"]:
            return False
        escala = max(ancho, alto)
        vertices = _simplificar_trayectoria(p, config["z_tolerancia"] * escala)
        vertices = _fusionar_vertices_cortos(vertices, 0.2 * escala, 4)
        if len(vertices) != 4:
            return False                                # incompleta (menos trazos) o enredada

        trazo_1, diagonal, trazo_3 = (vertices[1] - vertices[0], vertices[2] - vertices[1],
                                      vertices[3] - vertices[2])
        pendiente = config["z_pendiente_horizontal"]
        if abs(trazo_1[1]) > pendiente * abs(trazo_1[0]) or abs(trazo_3[1]) > pendiente * abs(trazo_3[0]):
            return False                                # los trazos de arriba y abajo no son horizontales
        if abs(trazo_1[0]) < config["z_trazo_min"] * ancho or abs(trazo_3[0]) < config["z_trazo_min"] * ancho:
            return False
        if diagonal[1] <= 0 or diagonal[1] < config["z_diagonal_min"] * alto \
           or abs(diagonal[0]) < config["z_diagonal_min"] * ancho:
            return False                                # la diagonal debe bajar y cruzar el ancho
        sentido_1, sentido_diagonal, sentido_3 = np.sign(trazo_1[0]), np.sign(diagonal[0]), np.sign(trazo_3[0])
        if sentido_1 == 0 or sentido_1 != sentido_3 or sentido_diagonal != -sentido_1:
            return False                                # la diagonal debe ir en sentido contrario
        if config["z_sentido"] and sentido_1 != config["z_sentido"]:
            return False
        return bool(vertices[3][1] - vertices[0][1] >= 0.6 * alto)  # termina más abajo de donde empezó

    # ------------------------------------------------------------
    #   Postura de la mano
    # ------------------------------------------------------------
    def _calcular_orientacion(self, vector_x, vector_y):
        """ARRIBA / ABAJO / LADO con histéresis para que no parpadee al girar la mano."""
        config = CONFIGURACION
        angulo = abs(math.degrees(math.atan2(vector_x, -vector_y)))  # 0 = arriba, 180 = abajo
        margen = config["histeresis_angulo"]
        previa = self._orientacion_previa
        if angulo <= config["angulo_vertical"] + (margen if previa == "ARRIBA" else 0):
            orientacion = "ARRIBA"
        elif angulo >= 180 - (config["angulo_abajo"] + (margen if previa == "ABAJO" else 0)):
            orientacion = "ABAJO"
        else:
            orientacion = "LADO"
        self._orientacion_previa = orientacion
        return orientacion

    def _dedos_con_histeresis(self, razones_extension):
        """Un dedo se levanta al superar 'extension' y solo se baja al caer bajo extension - histéresis."""
        config = CONFIGURACION
        nuevos = []
        for estaba_extendido, razon in zip(self._dedos_previos, razones_extension):
            umbral = config["extension"] - (config["histeresis_extension"] if estaba_extendido else 0.0)
            nuevos.append(razon > umbral)
        self._dedos_previos = nuevos
        return list(nuevos)

    @staticmethod
    def _razon_dudosa(razon):
        """True si el dedo está en la zona intermedia (ni claramente extendido ni claramente doblado)."""
        config = CONFIGURACION
        return config["extension"] - config["histeresis_extension"] <= razon <= config["extension"]

    def _registrar_trayectorias(self, instante, puntos, tamano_mano, dedos_extendidos, pulgar_abierto):
        cantidad = sum(dedos_extendidos)
        solo_indice = bool(dedos_extendidos[0] and cantidad == 1)
        solo_menique = bool(dedos_extendidos[3] and cantidad == 1 and not pulgar_abierto)
        punta_indice = puntos[INDICE_PUNTA] / tamano_mano
        punta_menique = puntos[MENIQUE_PUNTA] / tamano_mano
        self.historial_indice.append((instante, float(punta_indice[0]), float(punta_indice[1]), solo_indice))
        self.historial_menique.append((instante, float(punta_menique[0]), float(punta_menique[1]), solo_menique))

    # ------------------------------------------------------------
    #   Detección
    # ------------------------------------------------------------
    def detectar(self, puntos_mano, ancho, alto, instante=None):
        """Devuelve la letra (o "" si no hay ninguna). 'instante' (s) es opcional: solo para pruebas."""
        instante = time.monotonic() if instante is None else float(instante)

        # J o Z recién reconocidas: se mantienen un momento para que el estabilizador las confirme
        if self._gesto_retenido is not None:
            letra_retenida, fin_retencion = self._gesto_retenido
            if instante < fin_retencion:
                return letra_retenida
            self._gesto_retenido = None

        puntos = np.array([[punto.x * ancho, punto.y * alto] for punto in puntos_mano.landmark])
        tamano_mano = max(float(np.linalg.norm(puntos[MEDIO_NUDILLO] - puntos[MUNECA])), 1.0)

        def distancia(punto_a, punto_b):
            return float(np.linalg.norm(puntos[punto_a] - puntos[punto_b])) / tamano_mano

        self.historial_mano.append(puntos[MEDIO_NUDILLO] / tamano_mano)

        # Razón de extensión de índice, medio, anular y meñique
        razones_extension = [
            distancia(MUNECA, punta) / max(distancia(MUNECA, nudillo), 1e-6)
            for punta, nudillo in PARES_PUNTA_NUDILLO
        ]
        dedos_extendidos = self._dedos_con_histeresis(razones_extension)
        pulgar_abierto = distancia(PULGAR_PUNTA, MENIQUE_NUDILLO) > CONFIGURACION["pulgar_abierto"]
        pinza = distancia(PULGAR_PUNTA, INDICE_PUNTA) < CONFIGURACION["pinza"]

        # Orientación de la mano (vector muñeca -> nudillo medio)
        vector_x, vector_y = puntos[MEDIO_NUDILLO] - puntos[MUNECA]
        orientacion = self._calcular_orientacion(float(vector_x), float(vector_y))

        self._registrar_trayectorias(instante, puntos, tamano_mano, dedos_extendidos, pulgar_abierto)

        self.datos_depuracion = {
            "extendidos": dedos_extendidos,
            "razones": [round(razon, 2) for razon in razones_extension],
            "pulgar_abierto": pulgar_abierto,
            "pinza": pinza,
            "orientacion": orientacion,
            "dist_pulgar_indice": round(distancia(PULGAR_PUNTA, INDICE_PUNTA), 2),
            "dist_indice_medio": round(distancia(INDICE_PUNTA, MEDIO_PUNTA), 2),
            "dist_pulgar_medio": round(distancia(PULGAR_PUNTA, MEDIO_PUNTA), 2),
        }

        self._suprimir_respaldo = False
        letra = self._aplicar_reglas(distancia, razones_extension, dedos_extendidos,
                                     pulgar_abierto, pinza, orientacion, instante)
        if not letra and not self._suprimir_respaldo:
            letra = letra_original_AF(puntos_mano, ancho, alto)
        self.datos_depuracion["respaldo_suprimido"] = self._suprimir_respaldo
        return letra

    def _aplicar_reglas(self, distancia, razones_extension, dedos_extendidos,
                        pulgar_abierto, pinza, orientacion, instante=None):
        config = CONFIGURACION
        if instante is None:
            instante = time.monotonic()
        indice_arriba, medio_arriba, anular_arriba, menique_arriba = dedos_extendidos
        cantidad_extendidos = sum(dedos_extendidos)

        # ---- Solo índice extendido: Z (con trazo), D, P, Q, G, L
        if indice_arriba and cantidad_extendidos == 1:
            if self._detectar_z(instante):
                return self._confirmar_gesto("Z", instante)
            if self._en_movimiento(self.historial_indice, instante):
                return self._sin_decidir()  # dibujando: no mostrar D/G/L mientras tanto
            pulgar_toca_medio = distancia(PULGAR_PUNTA, MEDIO_PUNTA) < config["toca_medio"]
            if pulgar_toca_medio and orientacion != "ARRIBA":
                return "P"
            if orientacion == "ABAJO":
                return "Q"
            if orientacion == "LADO":
                return "G"
            if pulgar_toca_medio:
                # D comparte postura con el inicio de Z: se confirma solo si el índice está quieto
                if self._quieto(self.historial_indice, instante):
                    return "D"
                return self._sin_decidir()
            if pulgar_abierto:
                return "L"
            return self._sin_decidir()      # índice solo, sin letra estática definida

        # ---- Solo meñique extendido: Y (pulgar abierto), J (trazo) o I (quieto)
        if menique_arriba and cantidad_extendidos == 1:
            if pulgar_abierto:
                return "Y"
            if self._detectar_j(instante):
                return self._confirmar_gesto("J", instante)
            if self._en_movimiento(self.historial_menique, instante) \
               or not self._quieto(self.historial_menique, instante):
                return self._sin_decidir()  # moviéndose o recién formada: aún no es I
            return "I"

        # ---- Índice en gancho (X)
        if (not indice_arriba) and config["gancho_min"] < razones_extension[0] <= config["extension"] \
           and cantidad_extendidos == 0 and orientacion == "ARRIBA" \
           and razones_extension[1] < 1.35 and razones_extension[2] < 1.35 and razones_extension[3] < 1.35:
            return "X"

        # ---- Índice + medio: H, N, Ñ, R, U, K, V
        if indice_arriba and medio_arriba and not anular_arriba and not menique_arriba:
            if orientacion == "LADO":
                return "H"
            if orientacion == "ABAJO":
                # N/Ñ: dedos juntos hacia abajo y pulgar recogido (si no, no es N)
                if self._razon_dudosa(razones_extension[2]):
                    return self._sin_decidir()  # el anular está a medias: podría ser M
                if distancia(INDICE_PUNTA, MEDIO_PUNTA) > config["juntos_N"] \
                   or distancia(PULGAR_PUNTA, MENIQUE_NUDILLO) > config["pulgar_MN_max"]:
                    return self._sin_decidir()
                desplazamiento = self._desplazamiento_horizontal_mano()
                if desplazamiento > config["movimiento_enie"]:
                    return "Ñ"
                if desplazamiento > config["movimiento_enie"] * config["enie_zona_dudosa"]:
                    return self._sin_decidir()  # empezando a moverse: aún no se sabe si es N o Ñ
                return "N"
            separacion = distancia(INDICE_PUNTA, MEDIO_PUNTA)
            if separacion < config["juntos_R"]:
                return "R"
            if separacion < config["juntos_U"]:
                return "U"
            if distancia(PULGAR_PUNTA, MEDIO_ARTICULACION) < config["pulgar_K"]:
                return "K"
            return "V"

        # ---- Tres dedos: M (mano abajo), W
        if indice_arriba and medio_arriba and anular_arriba and not menique_arriba:
            if orientacion != "ABAJO":
                return "W"
            if self._razon_dudosa(razones_extension[3]) or self._razon_dudosa(razones_extension[2]):
                return self._sin_decidir()  # meñique o anular a medias: podría ser N o una mano abierta
            separacion = max(distancia(INDICE_PUNTA, MEDIO_PUNTA), distancia(MEDIO_PUNTA, ANULAR_PUNTA))
            if separacion <= config["juntos_M"] \
               and distancia(PULGAR_PUNTA, MENIQUE_NUDILLO) <= config["pulgar_MN_max"]:
                return "M"
            return self._sin_decidir()

        # ---- F (pinza + tres dedos arriba)
        if pinza and medio_arriba and anular_arriba and menique_arriba:
            return "F"

        # ---- B (mano abierta, pulgar pegado)
        if cantidad_extendidos == 4 and not pulgar_abierto:
            return "B"

        # ---- Sin dedos extendidos: O, C, A, T, S, E
        if cantidad_extendidos == 0:
            if pinza:
                return "O"
            if config["C_min"] < distancia(PULGAR_PUNTA, INDICE_PUNTA) < config["C_max"] \
               and min(razones_extension) > 1.15 and not pulgar_abierto:
                return "C"
            if pulgar_abierto:
                return "A"
            if distancia(PULGAR_PUNTA, INDICE_ARTICULACION) < config["pulgar_T"]:
                return "T"
            if distancia(PULGAR_PUNTA, MEDIO_ARTICULACION) < config["pulgar_S"]:
                return "S"
            if distancia(PULGAR_PUNTA, ANULAR_ARTICULACION) < config["pulgar_E"]:
                return "E"
        return ""


class EstabilizadorLetra:
    """Evita parpadeos: solo confirma una letra si domina los últimos fotogramas."""

    def __init__(self, tamano_historial=7, minimo_repeticiones=5):
        self.historial = deque(maxlen=tamano_historial)
        self.minimo_repeticiones = minimo_repeticiones

    def actualizar(self, letra):
        self.historial.append(letra)
        letra_mas_comun, veces = Counter(self.historial).most_common(1)[0]
        if letra_mas_comun and veces >= self.minimo_repeticiones:
            return letra_mas_comun
        return ""

    def limpiar(self):
        self.historial.clear()
