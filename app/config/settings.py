"""
Configuraciones globales del sistema, cámara, visión, audio y estilo institucional ESPOCH (Rojo y Blanco).
Optimizado para captura en tiempo real a alta velocidad (60 FPS), baja latencia y filtrado adaptativo.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# ==========================================
#         CONFIGURACIÓN DE CÁMARA
# ==========================================
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
TARGET_FPS = 60
CAMERA_BUFFER_SIZE = 1
USE_DSHOW = True                  # Forzar DirectShow en Windows para cero latencia
USE_MJPG = True                   # Forzar códec MJPG para descompresión por hardware

# ==========================================
#    DESACOPLAMIENTO DE INFERENCIA (IA)
# ==========================================
# Escala de reducción para MediaPipe (0.50 = 50% de ancho y alto con INTER_NEAREST)
# Permite renderizar a 960x540 nativo y procesar la IA a ~480x270 sin carga de CPU
PROCESS_SCALE = 0.50

# ==========================================
#      CONFIGURACIÓN DE MEDIAPIPE HANDS
# ==========================================
MP_MODEL_COMPLEXITY = 1           # 1 = Full/Balanced (alta fidelidad en 3D)
MP_MIN_DETECTION_CONFIDENCE = 0.75 # Reduce falsos positivos en reposo (>= 0.75)
MP_MIN_TRACKING_CONFIDENCE = 0.75  # Tracking robusto y continuo (>= 0.75)
MP_MAX_NUM_HANDS = 2

# ==========================================
#   FILTRO DINÁMICO ADAPTATIVO (ONE-EURO / EMA)
# ==========================================
# Elimina temblor (jitter) a baja velocidad y responde instantáneamente a alta velocidad
EMA_ALPHA_MIN = 0.22              # Suavizado intenso cuando la mano está quieta o lenta
EMA_ALPHA_MAX = 0.96              # Respuesta instantánea (cero lag) cuando la mano se mueve rápido
EMA_VELOCITY_THRESHOLD = 0.035    # Umbral de velocidad normalizada (distancia/segundo)
EMA_ALPHA = 0.68                  # Fallback para componentes legacy

# ==========================================
#      CONFIGURACIÓN DE SÍNTESIS DE VOZ (TTS)
# ==========================================
TTS_DEFAULT_ENABLED = True
TTS_SPEECH_RATE = 160
TTS_VOLUME = 1.0
TTS_COOLDOWN_LETTER = 1.8
TTS_COOLDOWN_WORD = 2.0
TTS_VOICE_LANG_PREFERENCE = ['spanish', 'español', 'es-es', 'mexico', 'helena', 'sabina', 'pablo']

# ==================
#   TEMA Y PALETA INSTITUCIONAL ESPOCH: ROJO Y BLANCO
#   - Rojo Politécnico (Color principal de identidad, botones y acentos)
#   - Blanco Puro (Textos principales, tarjetas de contraste y acentos limpios)
#   - Fondo Carbón Oscuro (#121214) para un look moderno de alto contraste
# ==================
THEME = {
    # Fondos y Paneles
    "bg_main": "#121214",         # Fondo carbón oscuro moderno
    "card_bg": "#1c1c21",         # Tarjetas y paneles principales
    "card_hover": "#26262b",      # Hover de tarjetas
    "border_red": "#dc2626",      # Borde rojo vibrante
    "border_soft": "#333338",     # Borde sutil

    # Rojos Institucionales ESPOCH
    "red_primary": "#dc2626",     # Rojo ESPOCH principal
    "red_hover": "#b91c1c",       # Rojo oscuro para hover
    "red_dark": "#991b1b",        # Rojo profundo
    "red_accent": "#ef4444",      # Rojo brillante para bordes y detalles
    "red_badge": "#3b1214",       # Fondo rojo vino para badges institucionales

    # Blancos y Legibilidad
    "text_white": "#ffffff",      # Blanco puro para textos y títulos
    "text_muted": "#cbd5e1",      # Blanco grisáceo para subtítulos
    "text_dark": "#121214",       # Texto oscuro para botones blancos

    # Botones
    "btn_red": "#dc2626",         # Botón rojo
    "btn_red_hover": "#b91c1c",
    "btn_white": "#ffffff",       # Botón blanco de contraste
    "btn_white_hover": "#f1f5f9",
    "btn_secondary": "#27272a",   # Botón secundario oscuro
    "btn_secondary_hover": "#3f3f46",

    # Estados
    "success_green": "#10b981",
    "warning_yellow": "#f59e0b"
}

VIDAS_FLAPPY = 3
PALABRAS_JUEGO = [
    "CASA", "GATO", "MESA", "LUNA", "PATO", "FLOR", "MANO", "ROSA",
    "SOL", "AGUA", "CIELO", "ARBOL", "LIBRO", "VIDA", "PAZ"
]