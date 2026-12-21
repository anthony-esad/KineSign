"""
Diccionario de umbrales, calibración geométrica y definiciones de gestos.
Permite añadir nuevos gestos de forma completamente declarativa.
"""

 
#              CONFIGURACIÓN / CALIBRACIÓN DE SEÑAS
 
# Umbrales normalizados por el tamaño de la palma (muñeca landmark 0 -> nudillo medio landmark 9).
# Las distancias son invariantes a la escala (cerca o lejos de la cámara).
CONFIG = {
    # Ratios de extensión (distancia muñeca->punta / muñeca->nudillo)
    "ext": 1.60,             # Ratio mínimo para considerar un dedo extendido
    "ext_relaxed": 1.45,     # Ratio para extensión moderada
    "gancho_min": 1.15,      # Dedo en gancho (X): entre gancho_min y ext
    "gancho_max": 1.55,      # Límite superior del gancho

    # Pulgar
    "pulgar_ext": 1.15,      # Distancia pulgar-meñique para pulgar abierto lateralmente
    "pulgar_up": 0.85,       # Pulgar apuntando hacia arriba
    "pulgar_in": 0.55,       # Pulgar pegado/recogido sobre la palma

    # Distancias interdigitales y pinzas (normalizadas)
    "pinza": 0.28,           # Pulgar e índice en contacto (O, F, OK)
    "toca_medio": 0.42,      # Pulgar toca dedo medio (D, P)
    "toca_anular": 0.45,     # Pulgar toca anular (E)
    "juntos_R": 0.22,        # Índice y medio cruzados / muy juntos (R)
    "juntos_U": 0.42,        # Índice y medio juntos en vertical (U); mayor = V
    "K_pulgar": 0.52,        # Pulgar apoyado entre índice y medio (K)
    "C_min": 0.35,           # Apertura mínima pulgar-índice para 'C'
    "C_max": 1.15,           # Apertura máxima pulgar-índice para 'C'
    "T_pulgar": 0.32,        # Pulgar metido bajo el índice (T)
    "S_pulgar": 0.45,        # Pulgar sobre el medio (S)
    "E_pulgar": 0.50,        # Pulgar sobre el anular (E)

    # Umbrales de movimiento dinámico
    "mov_jz": 1.8,           # Recorrido mínimo para letras con trazo (J, Z)
    "mov_n": 0.95,           # Desplazamiento horizontal de la mano para Ñ
    "buffer_trayectoria": 20 # Tamaño del buffer de puntos históricos
}

LETRAS_ALFABETO = list("ABCDEFGHIJKLMNÑOPQRSTUVWXYZ")

 
#        CATÁLOGO DECLARATIVO DE GESTOS ADICIONALES
 
# Estructura para registrar gestos extras (números, señas especiales)
# de forma extensible sin modificar código del clasificador:
# 'dedos': [pulgar, indice, medio, anular, menique] -> True: extendido, False: doblado, None: indiferente
DECLARATIVE_GESTURES = {
    # Números del 0 al 9
    "0": {
        "dedos": [False, False, False, False, False],
        "pinza": True,
        "orientacion": "ARRIBA"
    },
    "1": {
        "dedos": [False, True, False, False, False],
        "pinza": False,
        "orientacion": "ARRIBA"
    },
    "2": {
        "dedos": [False, True, True, False, False],
        "distancia_min": {"8_12": 0.40}, # Dedos separados (en V)
        "orientacion": "ARRIBA"
    },
    "3": {
        "dedos": [True, True, True, False, False],
        "orientacion": "ARRIBA"
    },
    "4": {
        "dedos": [False, True, True, True, True],
        "orientacion": "ARRIBA"
    },
    "5": {
        "dedos": [True, True, True, True, True],
        "orientacion": "ARRIBA"
    },

    # Gestos universales comunes
    "LIKE": {
        "dedos": [True, False, False, False, False],
        "orientacion": "ARRIBA",
        "pulgar_vertical": True
    },
    "DISLIKE": {
        "dedos": [True, False, False, False, False],
        "orientacion": "ABAJO",
        "pulgar_vertical": True
    },
    "ROCK": {
        "dedos": [False, True, False, False, True],
        "orientacion": "ARRIBA"
    },
    "AMOR_PAZ": {
        "dedos": [True, True, False, False, True],
        "orientacion": "ARRIBA"
    },
    "OK": {
        "dedos": [False, False, True, True, True],
        "pinza": True,
        "orientacion": "ARRIBA"
    }
}

# Niveles para el minijuego Flappy Señas
NIVELES_FLAPPY = [
    {"vel": 8, "hueco": 0.39, "sep": 0.50, "meta": 4},
    {"vel": 9, "hueco": 0.38, "sep": 0.46, "meta": 5},
    {"vel": 10, "hueco": 0.33, "sep": 0.42, "meta": 6},
    {"vel": 11, "hueco": 0.29, "sep": 0.40, "meta": 7},
    {"vel": 13, "hueco": 0.26, "sep": 0.38, "meta": 8},
]
