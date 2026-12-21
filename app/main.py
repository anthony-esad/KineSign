import datetime
import importlib
import json
import os
import re
import threading
import time
import unicodedata
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import messagebox

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # abre la webcam más rápido
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

from intro_splash import IntroVideo  # intro (mismo directorio)


# ============================================================
#                       CONFIGURACIÓN
# ============================================================
APP_NOMBRE = "KineSign"
APP_MARCA = "KINESIGN"
APP_VERSION = "BETA"
BASE_DIR = Path(__file__).resolve().parent
ASSETS = BASE_DIR / "assets"
if not ASSETS.exists():
    for alt in ("ASSETS", "Assets"):
        if (BASE_DIR / alt).is_dir():
            ASSETS = BASE_DIR / alt
            break

# ------------------------------------------------------------
#  VIDEOS DE LA GUÍA DE PALABRAS
#  Formato:  "palabra": "ruta/al/video.mp4"
#  La ruta puede ser relativa a la carpeta assets/videos o absoluta.
#  Si una palabra no está aquí, se busca assets/videos/<palabra>.mp4
# ------------------------------------------------------------
VIDEOS_PALABRAS = {
    "hola": "hola.mp4",
    "gracias": "gracias.mp4",
    "si": "si.mp4",
}

MODULO_RECONOCIMIENTO = "senavoz"

MAPA_SERVICIOS = {
    "abecedario": "modo_abecedario",
    "palabras": "modo_palabras",
    "flappy": "juego_flappy",
    "forma_palabra": "juego_forma_palabra",
    "hablar": "hablar",
    "hablar_letra": "hablar_letra",
    "detener_voz": "detener_voz",
    "cerrar_voz": "cerrar_voz",
}

# ------------------------------------------------------------
#  ESTADÍSTICAS DEL INICIO (las 4 tarjetas de arriba)
#    - ALFABETO BASE : letras totales menos las que pongas aquí (ej. ["Ñ", "Z"]).
#    - VOCABULARIO   : palabras del catálogo y videos .mp4 que haya en assets/videos.
#    - PALABRA DEL DÍA: cambia sola cada día (sale del catálogo de palabras).
#    - PRECISIÓN IA  : promedio guardado en ARCHIVO_STATS; muestra "—" hasta que
#                      se registre alguna medición (app.estadisticas.registrar_precision).
# ------------------------------------------------------------
ARCHIVO_STATS = BASE_DIR / "kinesing_stats.json"
LETRAS_EN_CALIBRACION = []

CREADO_POR = [
    "Max Quezada",
    "Marilyn Muñoz",
    "Gilmar Mashiant",
    "Anthony Muzha",
]


# ============================================================
#              PANEL DE COLORES  (EDÍTALO AQUÍ)
# ============================================================
# Todos los colores se cambian SOLO desde aquí, con códigos hex (#RRGGBB).
# Guarda el archivo y vuelve a ejecutar el programa para ver el cambio.
# De cada color el programa calcula solo los tonos del modo claro y oscuro.

COLOR_PRINCIPAL = "#0555C6"   # botones y menú lateral (el resto se calcula solo)
COLOR_GUIAS     = "#075FDB"   # pantallas de guías e instrucciones

# ------------------------------------------------------------
#  COLORES DE LAS TARJETAS (Inicio y Juegos)
#
#  Cada tarjeta tiene TRES colores que se editan por separado:
#     "color"  ->  la tarjeta: barra superior, botón, ícono y relleno suave
#     "borde"  ->  borde principal: el que se ve siempre, en reposo
#     "hover"  ->  borde + resplandor cuando pasas el mouse por encima
#
#  Escribe cada color como "#RRGGBB" (con comillas).
#  Si pones None en "borde" o "hover", el programa lo calcula solo a partir de "color".
# ------------------------------------------------------------
COLORES_TARJETAS = {
    "palabra": {"color": "#0A6CF1", "borde": "#BBD6FF", "hover": "#0A6CF1"},      # MODO PALABRA
    "abecedario": {"color": "#FFB703", "borde": "#FFE3A3", "hover": "#FFB703"},  # MODO ABECEDARIO
    "juegos": {"color": "#001F54", "borde": "#C9CEDD", "hover": "#001F54"},      # MODO JUEGOS
    "flappy": {"color": "#19C3FF", "borde": "#A9E8FF", "hover": "#19C3FF"},      # JUEGO: FLAPPY SEÑAS
    "forma": {"color": "#00296B", "borde": "#C9CEDD", "hover": "#00296B"},       # JUEGO: FORMA LA PALABRA
    "pizarra": {"color": "#10B981", "borde": "#A7F3D0", "hover": "#10B981"},     # MODO PIZARRA VIRTUAL
    "filtros": {"color": "#8B5CF6", "borde": "#DDD6FE", "hover": "#8B5CF6"},     # MODO FILTROS AR
}

# Colores fijos de la interfaz: (modo_claro, modo_oscuro)
COLORES = {
    "fondo": ("#f4f6fb", "#060a14"),          # lienzo de la aplicación
    "lateral": ("#FFFFFF", "#0b1220"),        # barra superior y menú lateral
    "borde": ("#DCE9F5", "#1E293B"),          # líneas divisorias
    "texto": ("#001F54", "#F1F5FF"),          # texto principal
    "texto_sub": ("#52627A", "#9AA9C7"),      # texto secundario
    "seccion": ("#6C84A8", "#6F82AB"),        # rótulos pequeños
    "card_bg": ("#FFFFFF", "#172033"),        # tarjetas
    "card_bg_h": ("#F0F8FF", "#1C2840"),      # tarjetas al pasar el mouse
    "card_border": ("#D6E6F5", "#141B2D"),    # borde de tarjetas
    "nav_txt": ("#475569", "#C5D1EA"),        # opciones del menú lateral
    "marca_g": ("#FFB703", "#FFB703"),
    "visor_bg": ("#2B2F36", "#16181D"),       # fondo gris de cámaras y videos
    # primario, primario_osc, texto_sobre_primario, celeste, celeste2 y nav_hover
    # se calculan solos a partir de COLOR_PRINCIPAL (ver aplicar_colores).
}

ESTILOS = {}   # estilo completo de cada tarjeta, calculado desde COLORES_TARJETAS


def _hex_valido(valor):
    return isinstance(valor, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", valor) is not None


def _a_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _a_hex(rgb):
    return "#%02X%02X%02X" % tuple(max(0, min(255, round(v))) for v in rgb)


def mezclar(a, b, t):
    """Mezcla dos colores hex: t=1 -> a, t=0 -> b."""
    return _a_hex([x * t + y * (1 - t) for x, y in zip(_a_rgb(a), _a_rgb(b))])


def mezclar_tupla(a, b, t):
    """Igual que mezclar pero con tuplas (claro, oscuro)."""
    return (mezclar(a[0], b[0], t), mezclar(a[1], b[1], t))


def luminancia(h):
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = _a_rgb(h)
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def brillar(h):
    """Versión del color que se ve bien sobre fondos oscuros."""
    lum = luminancia(h)
    if lum < 0.08:
        return mezclar("#3A8BFF", h, 0.6)
    if lum < 0.30:
        return mezclar("#FFFFFF", h, 0.25)
    return h


def texto_sobre(h):
    """Texto navy sobre colores claros, blanco sobre colores oscuros."""
    return "#001F54" if luminancia(h) > 0.40 else "#FFFFFF"


def crear_estilo(acento, borde=None, hover=None):
    """
    A partir de UN color calcula todo el estilo de una tarjeta (claro y oscuro).
      acento : color de la tarjeta (barra, botón, ícono...)
      borde  : borde en reposo en MODO CLARO (None = automático)
      hover  : borde + resplandor al pasar el mouse (None = el color de la tarjeta)
    Cada valor es una tupla (modo_claro, modo_oscuro).
    """
    br = brillar(acento)                 # versión luminosa: solo se usa para el hover
    base_osc = "#172033"                 # color base de las tarjetas en modo oscuro
    lum = luminancia(acento)

    boton_osc = acento if lum >= 0.06 else mezclar("#FFFFFF", acento, 0.14)

    borde_auto = (mezclar(acento, "#FFFFFF", 0.38), mezclar(acento, base_osc, 0.2))
    borde_card = (borde, borde_auto[1]) if borde else borde_auto
    hover_card = (hover, brillar(hover)) if hover else (acento, br)

    return dict(
        acento=acento,
        boton=(acento, boton_osc),
        acento_osc=(mezclar("#000000", acento, 0.18), mezclar("#000000", boton_osc, 0.18)),
        texto_boton=(texto_sobre(acento), texto_sobre(boton_osc)),
        fondo_card=(mezclar(acento, "#FFFFFF", 0.07), mezclar(acento, base_osc, 0.00000000000000001)),
        borde_card=borde_card,
        hover_card=hover_card,
        linea_card=borde_auto,
        acento_claro=(mezclar(acento, "#FFFFFF", 0.16), mezclar(acento, base_osc, 0.3)),
        texto_acento=("#001F54" if lum > 0.40 else acento, mezclar("#FFFFFF", br, 0.20)),
        acento_glifo=(mezclar("#000000", acento, 0.20) if lum > 0.40 else acento,
                      mezclar(acento, "#FFFFFF", 0.55)),
    )


def aplicar_colores():
    """Calcula ESTILOS (tarjetas) y los colores derivados del color principal."""
    ESTILOS.clear()
    for clave, c in COLORES_TARJETAS.items():
        ESTILOS[clave] = crear_estilo(c["color"].upper(),
                                      c.get("borde") and c["borde"].upper(),
                                      c.get("hover") and c["hover"].upper())
    ESTILOS["guias"] = crear_estilo(COLOR_GUIAS.upper())
    p = COLOR_PRINCIPAL.upper()
    br = brillar(p)
    COLORES.update({
        "primario": (p, br),
        "primario_osc": (mezclar("#000000", p, 0.20), p),
        "texto_sobre_primario": (texto_sobre(p), texto_sobre(br)),
        "celeste2": (mezclar(p, "#D5D5D5", 0.13), mezclar(br, "#0B1324", 0.24)),
        "celeste": (mezclar(p, "#FFFFFF", 0.24), mezclar(br, "#0B1324", 0.38)),
        "nav_hover": (mezclar(p, "#FFFFFF", 0.10), mezclar(br, "#0B1324", 0.18)),
    })


aplicar_colores()

# Colores SOLO de la Guía de Palabras: (modo_claro, modo_oscuro).
GP_TEXTO       = (COLORES["primario"][0], "#F4F4FC")
GP_SUAVE       = (COLORES["celeste2"][0], "#10142B")
GP_SUAVE_HOVER = (COLORES["celeste"][0], "#1F3E71")
GP_BOTON       = (COLORES["primario"][0], "#09137D")
GP_BOTON_HOVER = (COLORES["primario_osc"][0], "#1E3C6D")
GP_SOBRE_BOTON = (COLORES["texto_sobre_primario"][0], "#FFFFFF")

_estado_global = {"idioma": "es", "tema": "light"}


def color(clave):
    """Devuelve la tupla (light, dark) para widgets de CustomTkinter."""
    return COLORES.get(clave, ("#000000", "#FFFFFF"))


def color_actual(clave):
    """Devuelve el color hex actual según el tema seleccionado."""
    c = COLORES.get(clave, ("#000000", "#FFFFFF"))
    return c[1 if _estado_global["tema"] == "dark" else 0]


# ============================================================
#                      DATOS Y CONSTANTES
# ============================================================
LETRAS = list("ABCDEFGHIJKLMNÑOPQRSTUVWXYZ")

PALABRAS_CATALOGO = [
    {"palabra": "Hola", "categoria": "Saludos", "desc": "Saludo amistoso y común"},
    {"palabra": "Gracias", "categoria": "Cortesía", "desc": "Expresión de agradecimiento"},
    {"palabra": "Por favor", "categoria": "Cortesía", "desc": "Petición cordial"},
    {"palabra": "Sí", "categoria": "Básicos", "desc": "Afirmación o aceptación"},
    {"palabra": "No", "categoria": "Básicos", "desc": "Negación"},
    {"palabra": "Ayuda", "categoria": "Emergencia", "desc": "Solicitud de asistencia o apoyo"},
    {"palabra": "Bien", "categoria": "Estado", "desc": "Estado positivo o de conformidad"},
    {"palabra": "Perdón", "categoria": "Cortesía", "desc": "Disculpa o excusa"},
    {"palabra": "Amigo", "categoria": "Relaciones", "desc": "Compañero o amistad"},
    {"palabra": "Chao", "categoria": "Saludos", "desc": "Despedida informal"},
]


def modos_home():
    """Los modos de la pantalla de Inicio (con el estilo de color actual)."""
    return [
        dict(clave="cam_palabras", titulo="MODO PALABRA",
             desc="Detección continua de palabras en tiempo real con visión artificial MediaPipe.",
             accion="Iniciar Cámara", icono_boton="camara",
             icono="icon_palabras.png", glifo="palabras", **ESTILOS["palabra"]),
        dict(clave="cam_abecedario", titulo="MODO ABECEDARIO",
             desc="Práctica y retroalimentación instantánea letra por letra frente a la cámara.",
             accion="Iniciar Cámara", icono_boton="camara",
             icono="icon_abecedario.png", glifo="abecedario", **ESTILOS["abecedario"]),
        dict(clave="cam_pizarra", titulo="PIZARRA VIRTUAL 3D",
             desc="Dibuja en el aire con tu índice o forma figuras 3D calculando distancias y áreas.",
             accion="Abrir Pizarra", icono_boton="camara",
             icono="icon_pizarra.png", glifo="pizarra", **ESTILOS.get("pizarra", ESTILOS["palabra"])),
        dict(clave="cam_filtros", titulo="FILTROS AR Y ESPEJO",
             desc="Filtros de realidad aumentada en tiempo real con control por gestos (cerrar puño).",
             accion="Abrir Filtros", icono_boton="camara",
             icono="icon_filtros.png", glifo="filtros", **ESTILOS.get("filtros", ESTILOS["palabra"])),
        dict(clave="juegos", titulo="MODO JUEGOS",
             desc="Aprende jugando con control gestual dinámico: Flappy Señas y Forma la Palabra.",
             accion="Iniciar Juegos", icono_boton="mando",
             icono="icon_juegos.png", glifo="juegos", **ESTILOS["juegos"]),
    ]


def juegos_home():
    """Los dos juegos que aparecen al pulsar MODO JUEGOS."""
    return [
        dict(clave="flappy", titulo="JUEGO: FLAPPY SEÑAS",
             desc="Controla el vuelo del ave con tu dedo índice y supera obstáculos en tiempo real.",
             accion="Jugar Ahora", icono="icon_flappy.png", glifo="juegos", **ESTILOS["flappy"]),
        dict(clave="forma_palabra", titulo="JUEGO: FORMA LA PALABRA",
             desc="Resuelve retos formando palabras letra por letra frente a la cámara con tus señas.",
             accion="Jugar Ahora", icono="icon_forma_palabra.png", glifo="abecedario", **ESTILOS["forma"])
    ]


FAMILIA = "Segoe UI"


def resolver_familia():
    """Usa Inter (la fuente del diseño) si está instalada; si no, Segoe UI."""
    global FAMILIA
    try:
        disponibles = set(tkfont.families())
    except Exception:
        return
    for nombre in ("Inter", "Segoe UI Variable Text", "Segoe UI"):
        if nombre in disponibles:
            FAMILIA = nombre
            return


def fuente(tam, negrita=False):
    return ctk.CTkFont(family=FAMILIA, size=tam, weight="bold" if negrita else "normal")


def espaciar(texto):
    return "\u200a\u200a".join(texto)


# ============================================================
#                    SISTEMA DE TRADUCCIÓN
# ============================================================
TRADUCCIONES = {
    "es": {
        "subtitulo_sistema": "SISTEMA INTELIGENTE DE LENGUA DE SEÑAS",
        "plataforma": "Plataforma",
        "nav_seccion_ayuda": "AYUDA Y APRENDIZAJE",
        "nav_seccion_sistema": "SISTEMA",
        "voz_corta": "Voz",
        "sesion_ini": "▶  Iniciar Cámara",
        "sesion_det": "■  Detener Cámara",
        "sesion_listo": "Cámara lista para iniciar",
    },
    "en": {
        "subtitulo_sistema": "INTELLIGENT SIGN LANGUAGE SYSTEM",
        "plataforma": "Platform",
        "nav_seccion_ayuda": "HELP & LEARNING",
        "nav_seccion_sistema": "SYSTEM",
        "voz_corta": "Voice",
        "sesion_ini": "▶  Start Camera",
        "sesion_det": "■  Stop Camera",
        "sesion_listo": "Camera ready to start",
    },
}


def traducir(clave):
    tabla = TRADUCCIONES.get(_estado_global["idioma"], {})
    return tabla.get(clave) or TRADUCCIONES["es"].get(clave, clave)


# Textos fijos de la interfaz: español -> inglés (se aplican al cambiar de idioma).
TEXTOS_EN = {
    # Menú lateral
    "🏠  Inicio (Cámaras)": "🏠  Home (Cameras)",
    "💡  Instrucciones Generales": "💡  General Instructions",
    "🔤  Guía Abecedario": "🔤  Alphabet Guide",
    "🎬  Guía de Palabras": "🎬  Words Guide",
    "🎮  Instrucciones Juegos": "🎮  Game Instructions",
    "⚙️  Configuración": "⚙️  Settings",
    "ℹ️  Acerca de": "ℹ️  About",
    "←  Volver a Inicio": "←  Back to Home",
    # Inicio
    "Aprende, comunica, conecta.": "Learn, communicate, connect.",
    "RECONOCIMIENTO: ABECEDARIO": "RECOGNITION: ALPHABET",
    "Practica el abecedario en lengua de señas frente a la cámara con detección instantánea por IA.":
        "Practice the sign language alphabet in front of the camera with instant AI detection.",
    "RECONOCIMIENTO: PALABRAS": "RECOGNITION: WORDS",
    "Detecta y deletrea palabras de uso común en tiempo real con historial y retroalimentación.":
        "Detect common words in real time, with a history and instant feedback.",
    "JUEGO: FLAPPY SEÑAS": "GAME: FLAPPY SIGNS",
    "Controla el vuelo del ave con tu dedo índice y supera obstáculos en tiempo real.":
        "Steer the bird with your index finger and dodge obstacles in real time.",
    "JUEGO: FORMA LA PALABRA": "GAME: BUILD THE WORD",
    "Resuelve retos formando palabras letra por letra frente a la cámara con tus señas.":
        "Solve challenges by spelling words letter by letter with your signs.",
    "MODO PALABRA": "WORD MODE", "MODO ABECEDARIO": "ALPHABET MODE", "MODO JUEGOS": "GAMES MODE",
    "Detección continua de palabras en tiempo real con visión artificial MediaPipe.":
        "Continuous real-time word detection powered by MediaPipe computer vision.",
    "Práctica y retroalimentación instantánea letra por letra frente a la cámara.":
        "Practice with instant feedback, letter by letter, in front of the camera.",
    "Aprende jugando con control gestual dinámico: Flappy Señas y Forma la Palabra.":
        "Learn by playing with dynamic gesture control: Flappy Signs and Build the Word.",
    "Abrir": "Open", "Ver juegos": "See games", "Iniciar Juegos": "Start Games",
    # Tarjetas de estadísticas y pie del Inicio
    "ALFABETO BASE": "BASE ALPHABET", "VOCABULARIO": "VOCABULARY",
    "PALABRA DEL DÍA": "WORD OF THE DAY", "PRECISIÓN IA": "AI ACCURACY",
    "palabras": "words", "Abecedario A-Z • Ñ": "Alphabet A-Z • Ñ",
    "videos interactivos": "interactive videos", "Practiquemos juntos": "Let's practice together",
    "Cámara web: Lista": "Webcam: Ready", "MediaPipe 3D Activo": "MediaPipe 3D Active",
    "Pausado": "Paused",
    "Elige un modo para comenzar": "Choose a mode to get started",
    "Elige un juego": "Choose a game",
    "Selecciona el juego que quieres jugar.": "Select the game you want to play.",
    "←  Volver": "←  Back",
    "Iniciar Cámara": "Start Camera", "Jugar Ahora": "Play Now",
    # Cámara
    "Haz clic en 'Iniciar Cámara' para comenzar la detección en tiempo real.":
        "Click 'Start Camera' to begin real-time detection.",
    "Conectando cámara...": "Connecting camera...",
    "Iniciando el sensor de video y modelos de IA en segundo plano...":
        "Starting the video sensor and AI models in the background...",
    "Conectando...": "Connecting...",
    "Error al abrir cámara": "Could not open the camera",
    "Verifica que ninguna otra aplicación esté usando la cámara y presiona Iniciar.":
        "Make sure no other app is using the camera, then press Start.",
    "Reconocimiento de Abecedario (Cámara)": "Alphabet Recognition (Camera)",
    "Colócate frente a la cámara y realiza las letras con tu mano.":
        "Stand in front of the camera and sign the letters with your hand.",
    "Reconocimiento de Palabras (Cámara)": "Word Recognition (Camera)",
    "Realiza señas continuas para detectar y deletrear palabras completas.":
        "Sign continuously to detect and spell whole words.",
    "Flappy Señas (Juego)": "Flappy Signs (Game)",
    "Usa tu dedo índice y pellizca para mantener al ave en el aire.":
        "Use your index finger and pinch to keep the bird in the air.",
    "Forma la Palabra (Juego)": "Build the Word (Game)",
    "Observa la palabra objetivo y deletrea cada letra con tu mano.":
        "Look at the target word and spell each letter with your hand.",
    # Guía del abecedario
    "Guía Visual del Abecedario": "Visual Alphabet Guide",
    "Aprende y consulta la representación de cada letra del abecedario.":
        "Learn and look up how each letter of the alphabet is signed.",
    "▶ Practicar con Cámara": "▶ Practice with Camera",
    "Practicar letra": "Practice letter",
    "Espacio para imagen": "Image placeholder",
    # Guía de palabras
    "Guía de Palabras y Frases": "Words and Phrases Guide",
    "Consulta palabras clave y visualiza videos explicativos de la seña.":
        "Look up key words and watch videos showing each sign.",
    "Palabras Comunes": "Common Words",
    "🔊 Escuchar": "🔊 Listen", "▶ Reproducir": "▶ Play", "⏸ Pausar": "⏸ Pause", "🔁 Repetir": "🔁 Repeat",
    "Video no disponible": "Video not available",
    "Pronto se agregará el video demostrativo de esta seña.":
        "The demonstration video for this sign will be added soon.",
    "Categoría": "Category",
    "Saludos": "Greetings", "Cortesía": "Courtesy", "Básicos": "Basics", "Emergencia": "Emergency",
    "Estado": "Status", "Relaciones": "Relationships",
    "Saludo amistoso y común": "Friendly, common greeting",
    "Expresión de agradecimiento": "Expression of thanks",
    "Petición cordial": "Polite request",
    "Afirmación o aceptación": "Affirmation or acceptance",
    "Negación": "Negation",
    "Solicitud de asistencia o apoyo": "Request for assistance or support",
    "Estado positivo o de conformidad": "Positive state or agreement",
    "Disculpa o excusa": "Apology or excuse",
    "Compañero o amistad": "Companion or friendship",
    "Despedida informal": "Casual goodbye",
    # Configuración
    "Configuración del Sistema": "System Settings",
    "Personaliza la apariencia y el idioma de la interfaz.": "Customize the appearance and language of the interface.",
    "Tema Visual (Modo Oscuro / Claro)": "Visual Theme (Dark / Light Mode)",
    "Alterna entre una apariencia clara de alto contraste o tema oscuro descansado.":
        "Switch between a bright high-contrast look and a restful dark theme.",
    "Idioma de la Interfaz": "Interface Language",
    "Cambia el idioma de los menús y de la interfaz.": "Change the language of the menus and the interface.",
    "Personalizar colores": "Customize colors",
    "Toca un color para cambiarlo. Los cambios se guardan solos.":
        "Tap a color to change it. Changes are saved automatically.",
    "Restablecer colores": "Reset colors",
    "Elige un color": "Choose a color",
    "Color principal (botones y menú)": "Main color (buttons and menu)",
    "Tarjeta Modo Palabra": "Word Mode card",
    "Tarjeta Modo Abecedario": "Alphabet Mode card",
    "Tarjeta Modo Juegos": "Games Mode card",
    "Tarjeta Flappy Señas": "Flappy Signs card",
    "Tarjeta Forma la Palabra": "Build the Word card",
    "Guías e instrucciones": "Guides and instructions",
    # Acerca de
    f"Acerca de {APP_NOMBRE}": f"About {APP_NOMBRE}",
    "Información del proyecto y equipo de desarrollo.": "Project information and development team.",
    f"Versión de Software: {APP_VERSION}": f"Software Version: {APP_VERSION}",
    "Equipo de Desarrollo:": "Development Team:",
    "\"Aprende, comunica, conecta.\nLa tecnología también habla lengua de señas.\"":
        "\"Learn, communicate, connect.\nTechnology also speaks sign language.\"",
    # Instrucciones generales
    "Instrucciones Generales de Uso": "General Usage Instructions",
    "Sigue estos pasos y recomendaciones para obtener la máxima precisión con el sistema.":
        "Follow these steps and tips to get the best accuracy from the system.",
    "Prepara tu iluminación": "Set up your lighting",
    "Ubícate en un entorno con buena luz natural o artificial frontal. Evita ventanas a tu espalda (contraluz).":
        "Find a place with good natural or front-facing artificial light. Avoid windows behind you (backlight).",
    "Posición de tu mano": "Your hand position",
    "Coloca tu mano a una distancia de 50 cm a 1 metro de la cámara. Procura mantener la palma centrada y visible.":
        "Place your hand 50 cm to 1 meter from the camera. Keep your palm centered and visible.",
    "Elige el modo adecuado": "Choose the right mode",
    "Usa la sección Abecedario para letras aisladas, Palabras para vocabulario continuo y Juegos para ejercitar la memoria.":
        "Use Alphabet for single letters, Words for continuous vocabulary and Games to exercise your memory.",
    "Practica con calma": "Practice calmly",
    "Realiza cada gesto de forma fluida y mantén la seña durante medio segundo para permitir que la IA confirme la detección.":
        "Make each gesture smoothly and hold the sign for half a second so the AI can confirm the detection.",
    # Instrucciones de juegos
    "Instrucciones de Juegos Interactivos": "Interactive Games Instructions",
    "Aprende la dinámica de cada juego para practicar y divertirte.":
        "Learn how each game works so you can practice and have fun.",
    "🐦 Flappy Señas": "🐦 Flappy Signs",
    "🔡 Forma la Palabra": "🔡 Build the Word",
    "FLAPPY SEÑAS - Control Gestual": "FLAPPY SIGNS - Gesture Control",
    "Controla el vuelo del ave con tu mano frente a la cámara y supera cada obstáculo.":
        "Steer the bird with your hand in front of the camera and clear every obstacle.",
    "▶ Jugar Flappy Ahora": "▶ Play Flappy Now",
    "Detección de la Mano": "Hand Detection",
    "Ubica tu mano a distancia media de la cámara asegurando que tu dedo índice esté visible.":
        "Hold your hand at a medium distance from the camera and make sure your index finger is visible.",
    "Subir o Bajar": "Move Up or Down",
    "Mueve tu mano hacia arriba o abajo en el encuadre para guiar la altitud de vuelo del ave.":
        "Move your hand up or down in the frame to control the bird's altitude.",
    "Impulso Especial (Aleteo)": "Special Boost (Flap)",
    "Junta las yemas de tu dedo índice y pulgar (gesto de pellizco) para dar un aleteo y ganar impulso.":
        "Touch your index fingertip to your thumb (pinch gesture) to flap and gain a boost.",
    "Esquivar Tuberías": "Dodge the Pipes",
    "Pasa con precisión por el centro de las aberturas entre tuberías para sumar puntos y batir tu récord.":
        "Fly precisely through the center of each gap between pipes to score points and beat your record.",
    "FORMA LA PALABRA - Deletreo Interactivo": "BUILD THE WORD - Interactive Spelling",
    "Deletrea palabras letra por letra realizando las señas correspondientes en orden.":
        "Spell words letter by letter by making the matching signs in order.",
    "▶ Jugar Ahora": "▶ Play Now",
    "Observa la Palabra": "Watch the Word",
    "El juego mostrará la palabra objetivo y resaltará en color verde la letra actual requerida.":
        "The game shows the target word and highlights the current required letter in green.",
    "Realiza la Seña": "Make the Sign",
    "Haz la seña correspondiente a la letra indicada frente a la cámara de manera clara.":
        "Make the sign for the indicated letter clearly in front of the camera.",
    "Confirmación Automática": "Automatic Confirmation",
    "Al detectar la seña correcta, la casilla se completará y el sistema avanzará a la siguiente letra.":
        "When the correct sign is detected, the box is filled and the system moves on to the next letter.",
    "Completar y Pronunciación": "Finish and Pronunciation",
    "Al completar la palabra entera, la voz de Kine Sign la pronunciará en voz alta y ganarás la ronda.":
        "When you complete the whole word, Kine Sign's voice will say it out loud and you win the round.",
    # Menú lateral y modos de Inicio (Pizarra / Filtros)
    "🏠  Inicio": "🏠  Home",
    "💬  Modo Palabras": "💬  Words Mode",
    "🔤  Modo Abecedario": "🔤  Alphabet Mode",
    "🎨  Pizarra Virtual 3D": "🎨  3D Virtual Whiteboard",
    "✨  Filtros AR": "✨  AR Filters",
    "PIZARRA VIRTUAL 3D": "3D VIRTUAL WHITEBOARD",
    "Dibuja en el aire con tu índice o forma figuras 3D calculando distancias y áreas.":
        "Draw in the air with your index finger or form 3D shapes measuring distances and areas.",
    "Abrir Pizarra": "Open Whiteboard",
    "FILTROS AR Y ESPEJO": "AR FILTERS & MIRROR",
    "Filtros de realidad aumentada en tiempo real con control por gestos (cerrar puño).":
        "Real-time augmented reality filters with gesture control (close fist).",
    "Abrir Filtros": "Open Filters",
    # Pantallas Pizarra, Filtros y Palabras
    "Pizarra Virtual e Interactiva 3D": "Interactive 3D Virtual Whiteboard",
    "Dibuja en el aire con tu dedo índice o junta ambos índices para trazar figuras 3D con medidas.":
        "Draw in the air with your index finger or bring both index fingers together to draw 3D shapes with measurements.",
    "Modo: Dibujo ✏️": "Mode: Draw ✏️",
    "Modo: Figuras 📐": "Mode: Shapes 📐",
    "Figura: Cuadrado 📐": "Shape: Square 📐",
    "Figura: Circulo 📐": "Shape: Circle 📐",
    "Figura: Triangulo 📐": "Shape: Triangle 📐",
    "Figura: Linea 📐": "Shape: Line 📐",
    "Color: Cyan AR 🎨": "Color: Cyan AR 🎨",
    "Color: Verde 🎨": "Color: Green 🎨",
    "Color: Rojo 🎨": "Color: Red 🎨",
    "Color: Amarillo 🎨": "Color: Yellow 🎨",
    "Color: Blanco 🎨": "Color: White 🎨",
    "Color: Violeta 🎨": "Color: Purple 🎨",
    "👁️ Menú": "👁️ Menu",
    "👁️ Oculto": "👁️ Hidden",
    "💾 PNG": "💾 PNG",
    "Filtros AR y Espejo Mágico": "AR Filters & Magic Mirror",
    "Filtros de realidad aumentada. Cierra el puño derecho para cambiar o usa ambos índices para crear el recuadro mágico.":
        "Augmented reality filters. Close your right fist to switch or use both index fingers to create the magic frame.",
    "⏭️ Siguiente (o Puño)": "⏭️ Next (or Fist)",
    "Modo Frase 📝": "Sentence Mode 📝",
    # Varios
    "📷 Practicar en Cámara": "📷 Practice with Camera",
    "Error en la cámara:": "Camera error:",
}


# ---- Idiomas disponibles -------------------------------------
# Para agregar uno nuevo (ej. francés):
#   IDIOMAS["fr"]; TEXTOS["fr"] (mismas claves en español que TEXTOS_EN);
#   PALABRAS_I18N["fr"]; TRADUCCIONES["fr"]; y en senavoz.py TEXTOS_CAMARA["fr"] y PALABRAS_CAMARA["fr"].
IDIOMAS = {"es": "Español", "en": "English"}
TEXTOS = {"en": TEXTOS_EN}

PALABRAS_I18N = {
    "en": {"Hola": "Hello", "Gracias": "Thank you", "Por favor": "Please", "Sí": "Yes",
           "No": "No", "Ayuda": "Help", "Bien": "Good", "Perdón": "Sorry",
           "Amigo": "Friend", "Chao": "Bye"},
}


# ---- Idiomas SOLO para la Guía de Palabras --------------------
IDIOMAS_PALABRAS = {"es": "Español", "en": "English", "kichwa": "Kichwa", "shuar": "Shuar"}
PALABRAS_I18N["kichwa"] = {
    "Hola": "Imanalla", "Gracias": "Sulpayki", "Sí": "Ari", "No": "Mana", "Ayuda": "Yanapay",
    "Bien": "Alli", "Perdón": "Pampachaway", "Amigo": "Mashi", "Chao": "Kayakaman",
    "Por favor": "Allichu",
}
PALABRAS_I18N["shuar"] = {
    "Hola": "Penker pujusta", "Gracias": "Yusmal", "Sí": "Ee", "No": "Atsa", "Ayuda": "Yainmak",
    "Bien": "Penker", "Perdón": "Tsanurkata", "Amigo": "Amikru", "Chao": "Aukartiti",
    "Por favor": "Wait anentaimsata",
}
NOTAS_PALABRAS = {("shuar", "Por favor"): "aproximación de cortesía"}


def idioma_palabras_actual(ajustes):
    """Idioma de las palabras: el elegido con los botones, o el de la interfaz."""
    v = ajustes.get("idioma_palabras")
    if v in IDIOMAS_PALABRAS:
        return v
    return _estado_global["idioma"] if _estado_global["idioma"] in IDIOMAS_PALABRAS else "es"


def tr(texto):
    """Traduce un texto fijo de la interfaz según el idioma elegido."""
    tabla = TEXTOS.get(_estado_global["idioma"])
    if not tabla:
        return texto
    nucleo = texto.strip()
    if nucleo not in tabla:
        return texto
    inicio = texto[:len(texto) - len(texto.lstrip())]
    fin = texto[len(texto.rstrip()):]
    return inicio + tabla[nucleo] + fin


def nombre_palabra(palabra, idioma=None):
    """Nombre de una palabra del catálogo (idioma de la interfaz si no se indica otro)."""
    idioma = idioma or _estado_global["idioma"]
    return PALABRAS_I18N.get(idioma, {}).get(palabra, palabra)


def traducir_arbol(raiz):
    """Recorre los widgets y traduce los textos fijos (si el idioma no es español)."""
    if _estado_global["idioma"] == "es":
        return
    tipos = (ctk.CTkLabel, ctk.CTkButton, ctk.CTkSwitch, ctk.CTkCheckBox, ctk.CTkRadioButton)
    pila = [raiz]
    while pila:
        w = pila.pop()
        pila.extend(w.winfo_children())
        if isinstance(w, tipos):
            try:
                actual = w.cget("text")
            except Exception:
                continue
            if isinstance(actual, str) and actual.strip():
                nuevo = tr(actual)
                if nuevo != actual:
                    w.configure(text=nuevo)


# ============================================================
#              IMÁGENES Y CACHÉ EFICIENTE
# ============================================================
_cache_imagenes = {}


def _fuente_pil(tam):
    for nombre in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def _dibujar_glifo(tipo, color_hex):
    def f(lienzo, u):
        if tipo == "abecedario":
            lienzo.text((0.5 * u, 0.52 * u), "A", font=_fuente_pil(int(0.85 * u)), fill=color_hex, anchor="mm")
        elif tipo == "palabras":
            lienzo.rounded_rectangle((0.08 * u, 0.22 * u, 0.46 * u, 0.82 * u), 0.08 * u, fill=color_hex)
            lienzo.rounded_rectangle((0.54 * u, 0.22 * u, 0.92 * u, 0.82 * u), 0.08 * u, fill=color_hex)
        elif tipo == "juegos":
            lienzo.rounded_rectangle((0.08 * u, 0.28 * u, 0.92 * u, 0.76 * u), 0.22 * u, fill=color_hex)
            lienzo.rectangle((0.24 * u, 0.46 * u, 0.42 * u, 0.58 * u), fill="white")
            lienzo.rectangle((0.30 * u, 0.40 * u, 0.36 * u, 0.64 * u), fill="white")
            lienzo.ellipse((0.64 * u, 0.44 * u, 0.74 * u, 0.54 * u), fill="white")
            lienzo.ellipse((0.74 * u, 0.54 * u, 0.84 * u, 0.64 * u), fill="white")
        elif tipo == "pizarra":
            lienzo.rounded_rectangle((0.10 * u, 0.16 * u, 0.90 * u, 0.68 * u), 0.08 * u, fill=color_hex)
            lienzo.rectangle((0.46 * u, 0.68 * u, 0.54 * u, 0.86 * u), fill=color_hex)
            lienzo.rectangle((0.30 * u, 0.84 * u, 0.70 * u, 0.90 * u), fill=color_hex)
        elif tipo == "filtros":
            lienzo.polygon([(0.50 * u, 0.12 * u), (0.58 * u, 0.35 * u),
                            (0.82 * u, 0.40 * u), (0.64 * u, 0.54 * u),
                            (0.68 * u, 0.78 * u), (0.50 * u, 0.64 * u),
                            (0.32 * u, 0.78 * u), (0.36 * u, 0.54 * u),
                            (0.18 * u, 0.40 * u), (0.42 * u, 0.35 * u)], fill=color_hex)
        elif tipo == "camara":      # ícono del botón "Iniciar Cámara"
            lienzo.rounded_rectangle((0.06 * u, 0.26 * u, 0.64 * u, 0.74 * u), 0.10 * u, fill=color_hex)
            lienzo.polygon([(0.70 * u, 0.44 * u), (0.94 * u, 0.28 * u),
                            (0.94 * u, 0.72 * u), (0.70 * u, 0.56 * u)], fill=color_hex)
        elif tipo == "mando":       # ícono del botón "Iniciar Juegos" (botones recortados)
            hueco = (0, 0, 0, 0)
            lienzo.rounded_rectangle((0.04 * u, 0.26 * u, 0.96 * u, 0.78 * u), 0.24 * u, fill=color_hex)
            lienzo.rectangle((0.22 * u, 0.46 * u, 0.42 * u, 0.58 * u), fill=hueco)
            lienzo.rectangle((0.29 * u, 0.39 * u, 0.35 * u, 0.65 * u), fill=hueco)
            lienzo.ellipse((0.62 * u, 0.42 * u, 0.72 * u, 0.52 * u), fill=hueco)
            lienzo.ellipse((0.74 * u, 0.54 * u, 0.84 * u, 0.64 * u), fill=hueco)
    return f


def _glifo_pil(tipo, col, tam):
    px = max(tam) * 4
    img = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    _dibujar_glifo(tipo, col)(ImageDraw.Draw(img), px)
    return img.resize((tam[0], tam[1]), Image.LANCZOS)


def cargar_imagen(nombre, tam, glifo=None):
    """Carga assets/<nombre>; si no existe dibuja el glifo (el color puede ser (claro, oscuro))."""
    clave = (nombre, tam, glifo)
    if clave in _cache_imagenes:
        return _cache_imagenes[clave]
    img_claro = img_oscuro = None
    if nombre:
        ruta = ASSETS / nombre
        if ruta.exists():
            try:
                img_claro = img_oscuro = Image.open(ruta).convert("RGBA")
            except Exception:
                img_claro = img_oscuro = None
    if img_claro is None and glifo:
        tipo, col = glifo
        col_claro, col_oscuro = col if isinstance(col, tuple) else (col, col)
        img_claro = _glifo_pil(tipo, col_claro, tam)
        img_oscuro = _glifo_pil(tipo, col_oscuro, tam)
    if img_claro is None:
        return None
    w, h = img_claro.size
    esc = min(tam[0] / w, tam[1] / h)
    vis = (max(1, int(w * esc)), max(1, int(h * esc)))
    ci = ctk.CTkImage(light_image=img_claro, dark_image=img_oscuro, size=vis)
    _cache_imagenes[clave] = ci
    return ci


# ============================================================
#        ÍCONOS A COLOR (emoji dibujado o PNG propio)
# ============================================================
CARPETA_ICONOS = ASSETS / "iconos"

# clave -> emoji. Para cambiar un ícono: edita el emoji de aquí,
# o pon assets/iconos/<clave>.png (el PNG tiene prioridad).
ICONOS = {
    "inicio": "🏠",
    "instrucciones": "💡",
    "guia_abecedario": "🔤",
    "guia_palabras": "🎬",
    "instrucciones_juegos": "🎮",
    "configuracion": "⚙️",
    "acerca": "ℹ️",
    "sonido": "🔊",
    "camara": "📷",
    "repetir": "🔁",
    # Inicio (cámbialos aquí o con assets/iconos/<clave>.png)
    "stat_alfabeto": "🔤",
    "stat_vocabulario": "📡",
    "stat_palabra_dia": "🕒",
    "stat_precision": "✅",
    "pie_practica": "✅",
    "pie_mediapipe": "🖐️",
}


def _emoji_pil(emoji, lado=128):
    """Dibuja un emoji a color con la fuente de emojis del sistema."""
    emoji = emoji.replace("\ufe0f", "")
    for nombre, tam in (("seguiemj.ttf", lado), ("NotoColorEmoji.ttf", 109)):
        try:
            fuente_e = ImageFont.truetype(nombre, tam)
        except OSError:
            continue
        lienzo = Image.new("RGBA", (lado * 2, lado * 2), (0, 0, 0, 0))
        ImageDraw.Draw(lienzo).text((lado, lado), emoji, font=fuente_e,
                                    embedded_color=True, anchor="mm")
        recuadro = lienzo.getbbox()
        if recuadro:
            return lienzo.crop(recuadro)
    return None


def icono_color(clave, tam=22):
    """Devuelve un CTkImage a color para la clave, o None si no se pudo crear."""
    k = ("icono", clave, tam)
    if k in _cache_imagenes:
        return _cache_imagenes[k]
    img = None
    ruta = CARPETA_ICONOS / f"{clave}.png"
    if ruta.exists():
        try:
            img = Image.open(ruta).convert("RGBA")
        except Exception:
            img = None
    if img is None and clave in ICONOS:
        img = _emoji_pil(ICONOS[clave])
    if img is None:
        return None
    w, h = img.size
    lado = max(w, h)
    cuadro = Image.new("RGBA", (lado, lado), (0, 0, 0, 0))
    cuadro.paste(img, ((lado - w) // 2, (lado - h) // 2))
    ci = ctk.CTkImage(light_image=cuadro, dark_image=cuadro, size=(tam, tam))
    _cache_imagenes[k] = ci
    return ci


def logo_con_halo(lado=112, ancho=230, alto=140):
    """
    Logo (assets/logo3.png) con un difuminado azul suave DETRÁS, en una sola imagen.
    El halo se mezcla con el color de fondo de cada modo, así no aparece ningún recuadro.
    """
    clave = ("logo_halo", lado, ancho, alto)
    if clave in _cache_imagenes:
        return _cache_imagenes[clave]

    logo = None
    ruta = ASSETS / "logo3.png"
    if ruta.exists():
        try:
            logo = Image.open(ruta).convert("RGBA")
        except Exception:
            logo = None
    if logo is None:
        logo = _glifo_pil("pizarra", "#0A6CF1", (lado * 4, lado * 4))
    esc = min(lado / logo.width, lado / logo.height)
    logo = logo.resize((max(1, int(logo.width * esc)), max(1, int(logo.height * esc))), Image.LANCZOS)

    def componer(fondo_hex, halo_rgb, fuerza):
        base = Image.new("RGB", (ancho, alto), fondo_hex)
        mascara = Image.new("L", (ancho, alto), 0)
        ImageDraw.Draw(mascara).ellipse((ancho * 0.22, alto * 0.12, ancho * 0.78, alto * 0.88), fill=255)
        mascara = mascara.filter(ImageFilter.GaussianBlur(alto * 0.16)).point(lambda v: int(v * fuerza))
        base = Image.composite(Image.new("RGB", (ancho, alto), halo_rgb), base, mascara)
        base.paste(logo, ((ancho - logo.width) // 2, (alto - logo.height) // 2), logo)
        return base

    ci = ctk.CTkImage(light_image=componer(COLORES["fondo"][0], (147, 197, 253), 0.55),
                      dark_image=componer(COLORES["fondo"][1], (37, 99, 235), 0.50),
                      size=(ancho, alto))
    _cache_imagenes[clave] = ci
    return ci


class HeroeLogo(tk.Canvas):
    """
    Logo con un resplandor radial de FONDO (como un degradado que se apaga solo).

    El resplandor ocupa todo el ancho de la pantalla y se desvanece hasta valer
    EXACTAMENTE el color de fondo antes de llegar a cualquier borde, por eso no se ve
    ningún corte ni recuadro. El logo se dibuja encima, centrado en el brillo.

    Ajustes rápidos:
      BRILLO    : (color del resplandor, fuerza 0-1) para modo claro [0] y oscuro [1]
      CENTRO_Y  : altura del centro del brillo (0 = arriba, 1 = abajo)
      ALCANCE_X : ancho del brillo (múltiplo del alto del lienzo)
    """
    BRILLO = {0: ((120, 175, 250), 0.50), 1: ((26, 86, 200), 0.62)}
    CENTRO_Y = 0.58
    ALCANCE_X = 1.40

    def __init__(self, master, lado=120, alto=250):
        try:
            self._esc = float(ctk.ScalingTracker.get_window_scaling(master))
        except Exception:
            self._esc = 1.0
        super().__init__(master, highlightthickness=0, bd=0, bg=color_actual("fondo"),
                         height=round(alto * self._esc))
        self._lado_rel = lado / alto
        self._logo = self._cargar_logo(lado)
        self._clave = None
        self._foto = None
        self._id = None
        self._job = None
        self.bind("<Configure>", self._pedir_dibujo, add="+")

    @staticmethod
    def _cargar_logo(lado):
        logo = None
        ruta = ASSETS / "logo3.png"
        if ruta.exists():
            try:
                logo = Image.open(ruta).convert("RGBA")
            except Exception:
                logo = None
        if logo is None:
            logo = _glifo_pil("pizarra", "#0A6CF1", (lado * 4, lado * 4))
        return logo

    def _componer(self, w, h, oscuro):
        fondo = np.array(_a_rgb(COLORES["fondo"][oscuro]), dtype=np.float32)
        rgb, fuerza = self.BRILLO[oscuro]
        brillo = np.array(rgb, dtype=np.float32)
        cx, cy = w / 2, h * self.CENTRO_Y
        rx = min(h * self.ALCANCE_X, w / 2)
        ry = min(cy, h - cy)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2)
        t = np.clip(1 - d, 0, 1)
        a = (t * t * (3 - 2 * t) * fuerza)[..., None]      # caída suave (smoothstep)
        img = fondo * (1 - a) + brillo * a
        img += np.random.uniform(-0.6, 0.6, img.shape).astype(np.float32)   # evita bandas
        base = Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8), "RGB")

        lado = max(8, round(h * self._lado_rel))
        esc = min(lado / self._logo.width, lado / self._logo.height)
        logo = self._logo.resize((max(1, int(self._logo.width * esc)),
                                  max(1, int(self._logo.height * esc))), Image.LANCZOS)
        base.paste(logo, (round(cx - logo.width / 2), round(cy - logo.height / 2)), logo)
        return base

    def _pedir_dibujo(self, _e=None):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(40, self._dibujar)

    def _dibujar(self):
        self._job = None
        try:
            w, h = self.winfo_width(), self.winfo_height()
            if w < 50 or h < 50:
                return
            oscuro = 1 if ctk.get_appearance_mode() == "Dark" else 0
            clave = (w, h, oscuro)
            if clave == self._clave:
                return
            self._clave = clave
            self.configure(bg=color_actual("fondo"))
            self._foto = ImageTk.PhotoImage(self._componer(w, h, oscuro))
            if self._id is None:
                self._id = self.create_image(0, 0, anchor="nw", image=self._foto)
            else:
                self.itemconfigure(self._id, image=self._foto)
        except tk.TclError:
            pass

    def refrescar(self):
        """Redibuja al cambiar entre modo claro y oscuro."""
        self._clave = None
        self._pedir_dibujo()


# ============================================================
#         PUNTO DE CONEXIÓN CON LA LÓGICA REAL (senavoz.py)
# ============================================================
class Servicios:
    def __init__(self):
        self._funciones = {}

    def registrar(self, nombre, funcion):
        self._funciones[nombre] = funcion

    def existe(self, nombre):
        return nombre in self._funciones

    def ejecutar(self, nombre, *args, **kwargs):
        if nombre in self._funciones:
            try:
                return self._funciones[nombre](*args, **kwargs)
            except Exception as e:
                print(f"[Kine Sign] Error ejecutando servicio {nombre}: {e}")
        return None


def conectar_modulos(app):
    try:
        modulo = importlib.import_module(MODULO_RECONOCIMIENTO)
    except Exception as e:
        print(f"[Kine Sign] Advertencia: Módulo '{MODULO_RECONOCIMIENTO}' no encontrado o con error: {e}")
        return False
    ok = 0
    for servicio, nombre_fn in MAPA_SERVICIOS.items():
        fn = getattr(modulo, nombre_fn, None)
        if callable(fn):
            app.servicios.registrar(servicio, fn)
            ok += 1
    print(f"[Kine Sign] {ok}/{len(MAPA_SERVICIOS)} servicios conectados correctamente.")
    return ok > 0


class Estadisticas:
    """Guarda en un JSON pequeño la precisión de reconocimiento (para la tarjeta PRECISIÓN IA)."""

    def __init__(self, ruta=ARCHIVO_STATS):
        self.ruta = ruta
        self.mediciones = []
        try:
            if ruta.exists():
                leido = json.loads(ruta.read_text(encoding="utf-8"))
                if isinstance(leido, dict) and isinstance(leido.get("precision"), list):
                    self.mediciones = [float(v) for v in leido["precision"]]
        except Exception:
            pass

    def registrar_precision(self, valor):
        """Guarda una medición (0-1 o 0-100); se conservan las últimas 200."""
        try:
            v = float(valor)
        except (TypeError, ValueError):
            return
        self.mediciones = (self.mediciones + [round(v * 100 if v <= 1 else v, 2)])[-200:]
        try:
            self.ruta.write_text(json.dumps({"precision": self.mediciones}), encoding="utf-8")
        except Exception:
            pass

    def precision(self):
        """Promedio en % o None si todavía no hay mediciones."""
        return sum(self.mediciones) / len(self.mediciones) if self.mediciones else None


# ============================================================
#                      COMPONENTES VISUALES
# ============================================================
def ancho_fila_modos():
    """Ancho visible de la fila de 3 tarjetas de modo (las estadísticas se alinean con él)."""
    return 3 * TarjetaModo.W + 4 * TarjetaModo.MARGEN


def wordmark(master, tam):
    fila = ctk.CTkFrame(master, fg_color="transparent")
    ctk.CTkLabel(fila, text=APP_NOMBRE[:-1], font=fuente(tam, True),
                 text_color=color("texto")).pack(side="left")
    ctk.CTkLabel(fila, text=APP_NOMBRE[-1], font=fuente(tam, True),
                 text_color=color("marca_g")).pack(side="left")
    return fila


def caja(master, **kw):
    kw.setdefault("corner_radius", 18)
    kw.setdefault("fg_color", color("card_bg"))
    kw.setdefault("border_width", 1)
    kw.setdefault("border_color", color("card_border"))
    return ctk.CTkFrame(master, **kw)


def boton_primario(master, texto, comando, ancho=220):
    return ctk.CTkButton(master, text=texto, command=comando, width=ancho, height=44,
                         corner_radius=14, font=fuente(14, True),
                         fg_color=color("primario"), hover_color=color("primario_osc"),
                         text_color=color("texto_sobre_primario"))


# Tonos de las tarjetas de estadística: fondo del ícono y color del texto inferior,
# cada uno como (modo_claro, modo_oscuro).
TONOS = {
    "azul":  dict(tile=("#E8F0FE", "#15294F"), texto=("#0555C6", "#6EA8FF")),
    "ambar": dict(tile=("#FFF4D1", "#3A2E10"), texto=("#B45309", "#FBBF24")),
    "verde": dict(tile=("#DDF6EA", "#0F3A2E"), texto=("#059669", "#34D399")),
}


class TarjetaEstadistica(ctk.CTkFrame):
    """Tarjeta pequeña de métrica: título, valor grande, ícono a la derecha y una línea inferior."""

    def __init__(self, master, titulo, valor, icono, tono="azul", sufijo="", pie="", icono_pie=""):
        super().__init__(master, corner_radius=16, fg_color=color("card_bg"),
                         border_width=1, border_color=color("card_border"))
        self.pack_propagate(False)
        t = TONOS[tono]

        arriba = ctk.CTkFrame(self, fg_color="transparent")
        arriba.pack(fill="x", padx=16, pady=(9, 0))

        bloque = ctk.CTkFrame(arriba, fg_color="transparent")
        bloque.pack(side="left", anchor="n")
        ctk.CTkLabel(bloque, text=titulo, font=fuente(10, True), text_color=color("seccion"),
                     anchor="w").pack(anchor="w")
        fila_valor = ctk.CTkFrame(bloque, fg_color="transparent")
        fila_valor.pack(anchor="w", pady=(2, 0))
        ctk.CTkLabel(fila_valor, text=valor, font=fuente(24, True),
                     text_color=color("texto")).pack(side="left")
        if sufijo:
            ctk.CTkLabel(fila_valor, text=" " + sufijo, font=fuente(13),
                         text_color=color("texto_sub")).pack(side="left", anchor="s", pady=(0, 3))

        marco = ctk.CTkFrame(self, width=38, height=38, corner_radius=12, fg_color=t["tile"])
        marco.place(relx=1.0, x=-16, rely=0.5, anchor="e")
        marco.pack_propagate(False)
        ctk.CTkLabel(marco, text="", image=icono_color(icono, 18)).pack(expand=True)

        if pie:
            ctk.CTkLabel(self, text=(" " + pie) if icono_pie else pie,
                         image=icono_color(icono_pie, 12) if icono_pie else None, compound="left",
                         font=fuente(11, True), text_color=t["texto"], anchor="w"
                         ).pack(side="bottom", anchor="w", padx=16, pady=(0, 9))


class TarjetaBase(ctk.CTkFrame):
    """
    Tarjeta redondeada con efecto al pasar el mouse.

    Todo el dibujo (resplandor + borde + fondo redondeado) se genera con Pillow como
    UNA sola imagen suavizada que se pone DETRÁS del contenido. Así las esquinas
    quedan perfectas: ya no hay rectángulos de fondo cortando el brillo.

    Colores de cada tarjeta (se editan en COLORES_TARJETAS, arriba en el código):
      datos["fondo_card"] : relleno de la tarjeta
      datos["borde_card"] : borde principal (en reposo)
      datos["hover_card"] : borde + resplandor al pasar el mouse
    Las subclases solo definen el contenido en construir().
    """
    W, H = 240, 290
    RADIO = 16
    MARGEN = 14          # espacio reservado para el zoom y el resplandor
    ZOOM = (8, 10)       # cuánto crece (ancho, alto) al pasar el mouse
    BORDE = 1            # grosor del borde
    SOMBRA = 0.10        # sombra suave en reposo (0 = sin sombra)
    INSET = 6            # el contenido se separa del borde para no tocar las esquinas
    PASOS = 3            # pasos de la animación del zoom
    BRILLO = 0.70        # fuerza máxima del resplandor (0 a 1)
    DESENFOQUE = 3.0     # qué tan difuminado es el resplandor
    EXPANDIR = 2         # cuánto sale el resplandor del borde
    SUAVIZADO = 3        # supermuestreo para bordes sin dientes de sierra

    def __init__(self, master, datos, comando, numero=""):
        super().__init__(master, width=self.W + 2 * self.MARGEN, height=self.H + 2 * self.MARGEN,
                         fg_color="transparent")
        self.pack_propagate(False)
        self.grid_propagate(False)
        self.datos = datos
        self.comando = comando
        self.numero = numero
        self._activa = False
        self._n = 0                 # paso actual de la animación (0 = reposo, PASOS = hover)
        self._job = None
        self._cache = {}
        self._tam = (0, 0)
        self._id_img = None
        self._id_ven = None

        self.lienzo = tk.Canvas(self, highlightthickness=0, bd=0, bg=color_actual("fondo"))
        self.lienzo.place(x=0, y=0, relwidth=1, relheight=1)

        self.tarjeta = ctk.CTkFrame(self.lienzo, width=self.W - 2 * self.INSET,
                                    height=self.H - 2 * self.INSET, corner_radius=0,
                                    border_width=0, fg_color=datos["fondo_card"], bg_color=datos["fondo_card"])
        self.tarjeta.pack_propagate(False)

        self.construir(self.tarjeta)
        self._enlazar(self.tarjeta)
        for evento, fn in (("<Enter>", self._entrar), ("<Leave>", self._salir),
                           ("<Motion>", self._entrar), ("<Button-1>", self._clic)):
            self.lienzo.bind(evento, fn, add="+")
        self.lienzo.configure(cursor="hand2")
        self.lienzo.bind("<Configure>", lambda e: self._dibujar(), add="+")

    def construir(self, c):
        pass

    # ---- Dibujo ---------------------------------------------------
    def _renderizar(self, n, oscuro, w, h):
        """Crea la imagen completa (fondo + resplandor + tarjeta) para el paso n."""
        t = n / self.PASOS
        S = w / (self.W + 2 * self.MARGEN)          # escala real de pantalla
        d = self.datos
        fondo = color("fondo")[oscuro]
        relleno = d["fondo_card"][oscuro]
        reposo = d["borde_card"][oscuro]
        hover = d["hover_card"][oscuro]
        borde = mezclar(hover, reposo, t)           # el borde cambia suavemente de color

        cw = (self.W + self.ZOOM[0] * t) * S
        ch = (self.H + self.ZOOM[1] * t) * S
        x0, y0 = (w - cw) / 2, (h - ch) / 2

        base = Image.new("RGB", (w, h), fondo)
        if t > 0:
            ex = self.EXPANDIR * S
            mascara = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mascara).rounded_rectangle(
                (x0 - ex, y0 - ex, x0 + cw + ex, y0 + ch + ex),
                radius=self.RADIO * S + ex, fill=255)
            mascara = mascara.filter(ImageFilter.GaussianBlur(self.DESENFOQUE * S))
            fuerza = self.BRILLO * t
            mascara = mascara.point(lambda v: int(v * fuerza))
            base = Image.composite(Image.new("RGB", (w, h), hover), base, mascara)

        if self.SOMBRA > 0:
            sombra = Image.new("L", (w, h), 0)
            dy = 3 * S
            ImageDraw.Draw(sombra).rounded_rectangle((x0, y0 + dy, x0 + cw, y0 + ch + dy),
                                                     radius=self.RADIO * S, fill=255)
            sombra = sombra.filter(ImageFilter.GaussianBlur(5 * S))
            fuerza_s = self.SOMBRA * (1 - t)
            sombra = sombra.point(lambda v: int(v * fuerza_s))
            tinte = "#000000" if oscuro else "#001F54"
            base = Image.composite(Image.new("RGB", (w, h), tinte), base, sombra)

        # La tarjeta se dibuja ampliada y se reduce: bordes y esquinas suaves
        k = self.SUAVIZADO
        capa = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
        pincel = ImageDraw.Draw(capa)
        caja = (x0 * k, y0 * k, (x0 + cw) * k, (y0 + ch) * k)
        pincel.rounded_rectangle(caja, radius=self.RADIO * S * k, fill=borde)
        b = self.BORDE * S * k
        pincel.rounded_rectangle((caja[0] + b, caja[1] + b, caja[2] - b, caja[3] - b),
                                 radius=max(1, (self.RADIO - self.BORDE) * S * k), fill=relleno)
        capa = capa.resize((w, h), Image.LANCZOS)
        base.paste(capa, (0, 0), capa)
        return base

    def _foto(self, n, w, h):
        oscuro = 1 if ctk.get_appearance_mode() == "Dark" else 0
        clave = (oscuro, n)
        if clave not in self._cache:
            self._cache[clave] = ImageTk.PhotoImage(self._renderizar(n, oscuro, w, h))
        return self._cache[clave]

    def _dibujar(self, n=None):
        """Pone la imagen del paso n y ajusta el tamaño del contenido."""
        if n is None:
            n = self._n
        w, h = self.lienzo.winfo_width(), self.lienzo.winfo_height()
        if w < 20 or h < 20:
            return
        if (w, h) != self._tam:
            self._tam = (w, h)
            self._cache.clear()
            self.after(60, self._precalentar)
        foto = self._foto(n, w, h)

        S = w / (self.W + 2 * self.MARGEN)
        t = n / self.PASOS
        ancho = round((self.W + self.ZOOM[0] * t - 2 * self.INSET) * S)
        alto = round((self.H + self.ZOOM[1] * t - 2 * self.INSET) * S)
        if self._id_img is None:
            self._id_img = self.lienzo.create_image(0, 0, anchor="nw", image=foto)
            self._id_ven = self.lienzo.create_window(w / 2, h / 2, window=self.tarjeta,
                                                     width=ancho, height=alto)
        else:
            self.lienzo.itemconfigure(self._id_img, image=foto)
            self.lienzo.coords(self._id_ven, w / 2, h / 2)
            self.lienzo.itemconfigure(self._id_ven, width=ancho, height=alto)

    def _precalentar(self, n=1):
        """Prepara en segundo plano los pasos del hover para que la animación sea fluida."""
        try:
            w, h = self._tam
            if n > self.PASOS or w < 20 or not self.winfo_exists():
                return
            self._foto(n, w, h)
            self.after(25, lambda: self._precalentar(n + 1))
        except tk.TclError:
            pass

    def _set_appearance_mode(self, mode_string):
        super()._set_appearance_mode(mode_string)
        if getattr(self, "lienzo", None) is not None:
            try:
                self.lienzo.configure(bg=color_actual("fondo"))
                self._dibujar()
            except tk.TclError:
                pass

    # ---- Interacción ----------------------------------------------
    def _enlazar(self, w):
        w.bind("<Enter>", self._entrar, add="+")
        w.bind("<Leave>", self._salir, add="+")
        if not isinstance(w, ctk.CTkButton):
            w.bind("<Button-1>", self._clic, add="+")
        try:
            w.configure(cursor="hand2")
        except Exception:
            pass
        for h in w.winfo_children():
            if isinstance(h, ctk.CTkBaseClass):
                self._enlazar(h)

    def _puntero_dentro(self):
        try:
            px, py = self.winfo_pointerxy()
            x0, y0 = self.tarjeta.winfo_rootx(), self.tarjeta.winfo_rooty()
            w, h = self.tarjeta.winfo_width(), self.tarjeta.winfo_height()
        except tk.TclError:
            return False
        m = self.INSET + 2      # incluye el borde, que queda fuera del contenido
        return x0 - m <= px <= x0 + w + m and y0 - m <= py <= y0 + h + m

    def _entrar(self, _=None):
        if self._puntero_dentro():
            self._hover(True)

    def _salir(self, _=None):
        # Se espera un instante: al pasar de un hijo a otro tkinter dispara "Leave".
        self.after(30, self._revisar_salida)

    def _revisar_salida(self):
        try:
            if self._activa and not self._puntero_dentro():
                self._hover(False)
        except tk.TclError:
            pass

    def _clic(self, _=None):
        if self._puntero_dentro():
            self.comando()

    def _hover(self, activa):
        if activa == self._activa:
            return
        self._activa = activa
        self._animar()

    def _animar(self):
        if self._job:
            self.after_cancel(self._job)
            self._job = None
        self._n = max(0, min(self.PASOS, self._n + (1 if self._activa else -1)))
        self._dibujar(self._n)
        if 0 < self._n < self.PASOS:
            self._job = self.after(16, self._animar)


class TarjetaModo(TarjetaBase):
    """
    Tarjeta para elegir un modo: cuadro con ícono, título, descripción y botón.
    (También la usan los juegos; si recibe 'numero' lo muestra pequeño arriba a la derecha.)
    """
    W, H = 300, 262        # se recalculan con ajustar() según el ancho de la ventana

    @classmethod
    def ancho_para(cls, ancho_visible):
        """Ancho de tarjeta para que 3 tarjetas + sus huecos ocupen 'ancho_visible'."""
        return max(236, min(326, (ancho_visible - 4 * cls.MARGEN) // 3))

    @classmethod
    def ajustar(cls, ancho_visible):
        """Cambia el tamaño de TODAS las tarjetas de modo (alto = 80 % del ancho)."""
        cls.W = cls.ancho_para(ancho_visible)
        cls.H = max(256, round(cls.W * 0.80))

    def construir(self, c):
        d = self.datos

        # El botón inferior se empaca primero para que siempre quede visible.
        icono_btn = None
        if d.get("icono_boton"):
            icono_btn = cargar_imagen("", (18, 18), glifo=(d["icono_boton"], d["texto_boton"]))
        ctk.CTkButton(c, text=("  " + tr(d["accion"])) if icono_btn else tr(d["accion"]) + "  →",
                      image=icono_btn, compound="left", height=40, corner_radius=12,
                      font=fuente(13, True), fg_color=d["boton"], hover_color=d["acento_osc"],
                      text_color=d["texto_boton"], command=self.comando
                      ).pack(side="bottom", fill="x", padx=16, pady=(0, 16))

        # Ícono: cuadro suave con el color de la tarjeta
        fila = ctk.CTkFrame(c, fg_color="transparent")
        fila.pack(fill="x", padx=16, pady=(16, 0))
        marco_icono = ctk.CTkFrame(fila, width=52, height=52, corner_radius=14,
                                   fg_color=d["acento_claro"])
        marco_icono.pack(side="left")
        marco_icono.pack_propagate(False)
        col_glifo = d["acento_glifo"]
        img = cargar_imagen(d.get("icono", ""), (30, 30), glifo=(d["glifo"], col_glifo))
        ctk.CTkLabel(marco_icono, text="", image=img).pack(expand=True)

        if self.numero:
            ctk.CTkLabel(fila, text=self.numero, font=fuente(13, True),
                         text_color=d["texto_acento"]).pack(side="right", anchor="n")

        ctk.CTkLabel(c, text=d["titulo"], font=fuente(16, True), text_color=color("texto"),
                     anchor="w", justify="left", wraplength=self.W - 48).pack(anchor="w", padx=16, pady=(14, 0))
        ctk.CTkLabel(c, text=d["desc"], font=fuente(12), text_color=color("texto_sub"),
                     justify="left", anchor="w", wraplength=self.W - 48).pack(anchor="w", padx=16, pady=(6, 0))


class TarjetaModulo(TarjetaModo):
    """Tarjeta de un juego: mismo diseño que las de modo, un poco más ancha por sus textos."""
    W, H = 252, 300        # los juegos mantienen su tamaño fijo


# ============================================================
#                      CLASE BASE PANTALLA
# ============================================================
class Pantalla(ctk.CTkFrame):
    con_encabezado = True
    desplazable = False
    volver_a = "inicio"
    volver_txt = "←  Volver a Inicio"

    def __init__(self, app, titulo="", subtitulo=""):
        super().__init__(app.contenedor, fg_color=color("fondo"), corner_radius=0)
        self.app = app
        self.titulo_texto = titulo
        self.subtitulo_texto = subtitulo

        if self.con_encabezado:
            self._crear_encabezado()

        if self.desplazable:
            self.cuerpo = ctk.CTkScrollableFrame(self, fg_color="transparent",
                                                 scrollbar_button_color=color("celeste"),
                                                 scrollbar_button_hover_color=color("primario"))
            self.cuerpo.pack(fill="both", expand=True, padx=(28, 14), pady=(6, 14))
        else:
            self.cuerpo = ctk.CTkFrame(self, fg_color="transparent")
            self.cuerpo.pack(fill="both", expand=True, padx=32, pady=(6, 16))

        self.construir()

    def _crear_encabezado(self):
        cab = ctk.CTkFrame(self, fg_color="transparent")
        cab.pack(fill="x", padx=32, pady=(18, 6))

        self.btn_volver = ctk.CTkButton(
            cab, text=self.volver_txt, width=130, height=36, corner_radius=12,
            font=fuente(13, True), fg_color=color("celeste2"), text_color=color("primario"),
            hover_color=color("celeste"), border_width=1, border_color=color("borde"),
            command=lambda: self.app.mostrar(self.volver_a)
        )
        self.btn_volver.pack(side="left")

        bloque = ctk.CTkFrame(cab, fg_color="transparent")
        bloque.pack(side="left", padx=16)

        self.lbl_cab_tit = ctk.CTkLabel(bloque, text=self.titulo_texto, font=fuente(24, True),
                                        text_color=color("texto"), anchor="w")
        self.lbl_cab_tit.pack(anchor="w")

        self.lbl_cab_sub = ctk.CTkLabel(bloque, text=self.subtitulo_texto, font=fuente(13),
                                        text_color=color("texto_sub"), anchor="w")
        self.lbl_cab_sub.pack(anchor="w")

    def construir(self):
        pass

    def refrescar_tema(self):
        self.configure(fg_color=color("fondo"))

    def al_mostrar(self):
        pass

    def al_ocultar(self):
        pass


# ============================================================
#       PANTALLA 1: INICIO (PUNTO PRINCIPAL PARA CÁMARAS)
# ============================================================
class PantallaInicio(Pantalla):
    """
    Inicio, de arriba hacia abajo:
      1. Frase "Aprende, comunica, conecta."
      2. Héroe: logo con halo, nombre y subtítulo
      3. Cuatro tarjetas de estadística
      4. Tarjetas de modo (Palabra, Abecedario, Pizarra, Filtros, Juegos)
      5. Pie de estado (cámara y motor MediaPipe)
    El tamaño de las tarjetas se adapta al ancho de la ventana (_ajustar_ancho).
    """
    con_encabezado = False
    desplazable = True

    def construir(self):
        self._ancho_aplicado = None
        self._job_ancho = None

        # Frase en la esquina superior derecha con línea tricolor (azul marino, celeste, dorado)
        frase = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        frase.place(relx=1.0, x=-24, y=10, anchor="ne")
        ctk.CTkLabel(frase, text="Aprende, comunica, conecta.",
                     font=ctk.CTkFont(family=FAMILIA, size=13, slant="italic"),
                     text_color=color("texto_sub")).pack(anchor="e")
        lineas = ctk.CTkFrame(frase, fg_color="transparent")
        lineas.pack(anchor="e", pady=(3, 0))
        for col in ("#001F54", "#0077B6", "#FFB703"):
            ctk.CTkFrame(lineas, width=48, height=4, corner_radius=0, fg_color=col).pack(side="left")
        frase.lift()

        # Héroe: logo (assets/logo3.png) con halo, nombre y subtítulo
        self.heroe = HeroeLogo(self.cuerpo, lado=150, alto=130)
        self.heroe.pack(fill="x", pady=(0, 0))
        centro = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        centro.pack(pady=(0, 0))

        wordmark(centro, 42).pack(pady=(0, 0))
        ctk.CTkLabel(centro, text=espaciar(traducir("subtitulo_sistema")),
                     font=fuente(12, True), text_color=color("texto_sub")).pack(pady=(2, 0))

        # Zona de contenido: menú (estadísticas + modos) <-> selección de juegos
        self.zona = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        self.zona.pack(pady=(10, 4))
        self.vista_menu = ctk.CTkFrame(self.zona, fg_color="transparent")
        self.vista_juegos = ctk.CTkFrame(self.zona, fg_color="transparent")
        self._construir_menu()
        self._construir_juegos()
        self._mostrar_menu()

        self._construir_estado()

        self.after(100, frase.lift)
        self.bind("<Configure>", self._al_redimensionar, add="+")

    def refrescar_tema(self):
        super().refrescar_tema()
        self.heroe.refrescar()

    # ---- Adaptación al ancho de la ventana ---------------------------
    def _al_redimensionar(self, _evento=None):
        """Espera a que termine de cambiar el tamaño de la ventana antes de ajustar."""
        if self._job_ancho:
            self.after_cancel(self._job_ancho)
        self._job_ancho = self.after(180, self._ajustar_ancho)

    def _ajustar_ancho(self):
        """Recalcula el tamaño de las tarjetas de modo y reconstruye el menú si cambió bastante."""
        self._job_ancho = None
        try:
            disponible = self.winfo_width() - 90          # menos márgenes laterales
        except tk.TclError:
            return
        if disponible < 400:                              # pantalla aún no visible
            return
        visible = min(1024, disponible)                   # el diseño nunca pasa de ~1024 px
        nuevo = TarjetaModo.ancho_para(visible)
        if self._ancho_aplicado is not None and abs(nuevo - self._ancho_aplicado) < 6:
            return
        TarjetaModo.ajustar(visible)
        self._ancho_aplicado = TarjetaModo.W
        for w in self.vista_menu.winfo_children():
            w.destroy()
        self._construir_menu()
        self.pie_estado.configure(width=ancho_fila_modos())
        traducir_arbol(self.vista_menu)

    # ---- Estadísticas -------------------------------------------------
    def _datos_stats(self):
        """Datos reales de las 4 tarjetas (ver ESTADÍSTICAS DEL INICIO arriba en el código)."""
        total = len(LETRAS)
        listas = total - len(LETRAS_EN_CALIBRACION)
        carpeta = ASSETS / "videos"
        n_videos = len(list(carpeta.glob("*.mp4"))) if carpeta.is_dir() else 0
        palabra = PALABRAS_CATALOGO[datetime.date.today().toordinal() % len(PALABRAS_CATALOGO)]["palabra"]
        prec = self.app.estadisticas.precision()
        return [
            dict(titulo="ALFABETO BASE", valor=str(listas), sufijo=f"/ {total}", icono="stat_alfabeto",
                 tono="azul", pie="Abecedario A-Z • Ñ"),
            dict(titulo="VOCABULARIO", valor=str(len(PALABRAS_CATALOGO)), sufijo="palabras",
                 icono="stat_vocabulario", tono="azul",
                 pie=f"{n_videos} " + tr("videos interactivos")),
            dict(titulo="PALABRA DEL DÍA", valor=nombre_palabra(palabra).upper(), icono="stat_palabra_dia",
                 tono="ambar", pie="Practiquemos juntos", icono_pie="pie_practica"),
            dict(titulo="PRECISIÓN IA", valor=f"{prec:.1f}%" if prec is not None else "—",
                 icono="stat_precision", tono="verde", pie="MediaPipe 3D Sensor"),
        ]

    def _pintar_stats(self):
        """(Re)dibuja las 4 tarjetas de estadística."""
        for w in self.frame_stats.winfo_children():
            w.destroy()
        for i, d in enumerate(self._datos_stats()):
            for clave in ("titulo", "sufijo", "pie"):
                if d.get(clave):
                    d[clave] = tr(d[clave])
            TarjetaEstadistica(self.frame_stats, **d).grid(row=0, column=i, sticky="nsew", padx=14)

    # ---- Menú de modos ------------------------------------------------
    def _construir_menu(self):
        ctk.CTkLabel(self.vista_menu, text=tr("Elige un modo para comenzar"), font=fuente(14),
                     text_color=color("texto_sub")).pack(pady=(0, 16))

        # Las estadísticas se alinean con la fila de tarjetas (28 px extra = márgenes de cada celda)
        self.frame_stats = ctk.CTkFrame(self.vista_menu, fg_color="transparent",
                                        width=ancho_fila_modos() + 28, height=108)
        self.frame_stats.pack(pady=(0, 14))
        self.frame_stats.grid_propagate(False)
        self.frame_stats.grid_rowconfigure(0, weight=1)
        for i in range(4):
            self.frame_stats.grid_columnconfigure(i, weight=1, uniform="stats")
        self._pintar_stats()

        fila = ctk.CTkFrame(self.vista_menu, fg_color="transparent")
        fila.pack()
        self.tarjetas = []
        for i, datos in enumerate(modos_home()):
            if datos["clave"] == "juegos":
                cmd = self._mostrar_juegos
            else:
                cmd = lambda c=datos["clave"]: self.app.mostrar(c)
            t = TarjetaModo(fila, datos, cmd)
            t.grid(row=i // 3, column=i % 3, padx=4, pady=4)
            self.tarjetas.append(t)

    # ---- Pie de estado --------------------------------------------------
    def _construir_estado(self):
        """Línea inferior: cámara lista, motor MediaPipe y versión."""
        self.pie_estado = ctk.CTkFrame(self.cuerpo, fg_color="transparent",
                                       width=ancho_fila_modos(), height=34)
        self.pie_estado.pack(pady=(6, 10))
        self.pie_estado.pack_propagate(False)
        ctk.CTkFrame(self.pie_estado, height=1, corner_radius=0, fg_color=color("borde")).pack(fill="x")
        fila = ctk.CTkFrame(self.pie_estado, fg_color="transparent")
        fila.pack(fill="both", expand=True)

        verde = TONOS["verde"]["texto"]
        ctk.CTkFrame(fila, width=8, height=8, corner_radius=4, fg_color=verde).pack(side="left", padx=(2, 6))
        ctk.CTkLabel(fila, text=tr("Cámara web: Lista"), font=fuente(11, True),
                     text_color=verde).pack(side="left")
        ctk.CTkLabel(fila, text="•", font=fuente(11), text_color=color("seccion")).pack(side="left", padx=12)
        ctk.CTkLabel(fila, text=" " + tr("MediaPipe 3D Activo"), image=icono_color("pie_mediapipe", 14),
                     compound="left", font=fuente(11, True), text_color=color("primario")).pack(side="left")
        ctk.CTkLabel(fila, text=f"{APP_NOMBRE} {APP_VERSION}", font=fuente(11),
                     text_color=color("seccion")).pack(side="right", padx=2)

    def _construir_juegos(self):
        cab = ctk.CTkFrame(self.vista_juegos, fg_color="transparent")
        cab.pack(fill="x", pady=(0, 16))
        ctk.CTkButton(cab, text="←  Volver", width=110, height=36, corner_radius=12,
                      font=fuente(13, True), fg_color=color("celeste2"), text_color=color("primario"),
                      hover_color=color("celeste"), border_width=1, border_color=color("borde"),
                      command=self._mostrar_menu).pack(side="left")
        bloque = ctk.CTkFrame(cab, fg_color="transparent")
        bloque.pack(side="left", padx=16)
        ctk.CTkLabel(bloque, text="Elige un juego", font=fuente(20, True),
                     text_color=color("texto"), anchor="w").pack(anchor="w")
        ctk.CTkLabel(bloque, text="Selecciona el juego que quieres jugar.", font=fuente(12),
                     text_color=color("texto_sub"), anchor="w").pack(anchor="w")

        fila = ctk.CTkFrame(self.vista_juegos, fg_color="transparent")
        fila.pack()
        juegos = juegos_home()
        self.tarjetas_juegos = []
        for i, datos in enumerate(juegos):
            t = TarjetaModulo(fila, datos, lambda c=datos["clave"]: self.app.mostrar(c), numero=f"{i+1:02d}")
            t.grid(row=0, column=i, padx=6, pady=4)
            self.tarjetas_juegos.append(t)

    def _mostrar_menu(self):
        self.vista_juegos.pack_forget()
        self.vista_menu.pack()

    def _mostrar_juegos(self):
        self.vista_menu.pack_forget()
        self.vista_juegos.pack()

    def al_mostrar(self):
        self._mostrar_menu()
        self._pintar_stats()          # la palabra del día y la precisión pueden haber cambiado


# ============================================================
#     PANTALLAS DE SESIÓN DE CÁMARA (OPTIMIZACIÓN DE VIDEO)
# ============================================================
class PantallaSesionCamara(Pantalla):
    """
    Pantalla integrada de cámara y reconocimiento.
    Optimización clave de rendimiento:
      - Renderizado acelerado por OpenCV en lugar de PIL.
      - Inicialización asíncrona en hilo separado para evitar cuadros negros y congelamientos.
    """
    clave_sesion = ""
    glifo = "abecedario"
    permite_pausa = False        # Abecedario y Palabras la activan (barra espaciadora)

    def construir(self):
        self._pausado = False
        self.motor = None
        self.sesion = None
        self._ultimo_f = None
        self._foto = None
        self._job = None
        self._final_visible = False
        self._conectando = False

        self.cuerpo.grid_columnconfigure(0, weight=1)
        self.cuerpo.grid_rowconfigure(0, weight=1)

        # Panel contenedor de cámara
        self.panel = ctk.CTkFrame(self.cuerpo, corner_radius=20, fg_color=color("visor_bg"))
        self.panel.grid(row=0, column=0, sticky="nsew", pady=(6, 10))

        # Visor de video (Label de Tkinter nativo para máxima velocidad)
        self.visor = tk.Label(self.panel, bg=color_actual("visor_bg"), bd=0, highlightthickness=0)

        # Aviso de pausa (arriba al centro del visor)
        self.lbl_pausa = ctk.CTkLabel(self.panel, text="⏸  " + tr("Pausado"), font=fuente(13, True),
                                      text_color="white", fg_color="#0F172A", corner_radius=12,
                                      height=30, width=120)

        # Placeholder inicial centrado
        self.centro_espera = ctk.CTkFrame(self.panel, fg_color="transparent")
        self.centro_espera.place(relx=0.5, rely=0.5, anchor="center")

        img_glifo = cargar_imagen("", (72, 72), glifo=(self.glifo, "#16C3FF"))
        ctk.CTkLabel(self.centro_espera, text="", image=img_glifo).pack()

        self.lbl_t = ctk.CTkLabel(self.centro_espera, text=traducir("sesion_listo"),
                                  font=fuente(22, True), text_color="white")
        self.lbl_t.pack(pady=(10, 4))

        self.lbl_d = ctk.CTkLabel(self.centro_espera,
                                  text=tr("Haz clic en 'Iniciar Cámara' para comenzar la detección en tiempo real."),
                                  font=fuente(13), text_color="#94A3B8", justify="center", wraplength=480)
        self.lbl_d.pack()

        # Modal final de fin de juego
        self.final_frame = ctk.CTkFrame(self.panel, corner_radius=20, fg_color=("#0A2A63", "#0A2A63"), border_width=2)
        self.lbl_ft = ctk.CTkLabel(self.final_frame, text="", font=fuente(24, True), text_color="white")
        self.lbl_ft.pack(padx=40, pady=(20, 6))
        self.lbl_fm = ctk.CTkLabel(self.final_frame, text="", font=fuente(14), text_color="#CBD5E1", justify="center")
        self.lbl_fm.pack(padx=40, pady=(0, 12))
        self.fila_final_btns = ctk.CTkFrame(self.final_frame, fg_color="transparent")
        self.fila_final_btns.pack(padx=24, pady=(0, 20))

        # Barra de controles inferior
        barra = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        barra.grid(row=1, column=0, sticky="ew")

        self.sw_voz = ctk.CTkSwitch(barra, text=traducir("voz_corta"), font=fuente(13),
                                    progress_color=color("primario"), command=self._toggle_voz)
        self.sw_voz.pack(side="left", padx=(4, 12))
        self._extra_barra(barra)

        self.btn_control = boton_primario(barra, traducir("sesion_ini"), self.alternar_camara, 200)
        self.btn_control.pack(side="right")

    def _extra_barra(self, barra):
        """Las subclases pueden agregar controles a la barra inferior."""
        pass

    def _toggle_voz(self):
        self.app.ajustes["voz"] = bool(self.sw_voz.get())
        if self.sesion:
            self.sesion.poner_voz(self.app.ajustes["voz"])
        elif not self.app.ajustes["voz"]:
            self.app.servicios.ejecutar("detener_voz")

    def alternar_camara(self):
        if self.motor:
            self._detener()
        else:
            self._iniciar()

    def alternar_pausa(self):
        """Barra espaciadora: congela el visor y silencia la voz (solo Abecedario y Palabras)."""
        if not (self.permite_pausa and self.motor):
            return
        self._pausado = not self._pausado
        if self._pausado:
            self.lbl_pausa.place(relx=0.5, y=14, anchor="n")
            self.lbl_pausa.lift()
        else:
            self.lbl_pausa.place_forget()
        if self.sesion:
            try:
                self.sesion.poner_voz(bool(self.app.ajustes.get("voz", True)) and not self._pausado)
            except Exception:
                pass
            pausar = getattr(self.sesion, "poner_pausa", None)   # si senavoz.py lo ofrece, se usa
            if callable(pausar):
                try:
                    pausar(self._pausado)
                except Exception:
                    pass

    def _iniciar(self):
        if self._conectando or self.motor:
            return
        self._conectando = True
        self.lbl_t.configure(text=tr("Conectando cámara..."))
        self.lbl_d.configure(text=tr("Iniciando el sensor de video y modelos de IA en segundo plano..."))
        self.btn_control.configure(state="disabled", text=tr("Conectando..."))

        def _hilo_inicio():
            try:
                modulo = importlib.import_module(MODULO_RECONOCIMIENTO)
                SESIONES = modulo.SESIONES
                MotorSesion = modulo.MotorSesion
                sesion_obj = SESIONES[self.clave_sesion](self.app.ajustes)
                motor_obj = MotorSesion(sesion_obj, self.app.ajustes.get("camara", "auto"))
                ok = motor_obj.iniciar()
            except Exception:
                import traceback
                traceback.print_exc()
                ok = False
                sesion_obj = None
                motor_obj = None

            try:
                self.after(0, lambda: self._post_inicio(ok, sesion_obj, motor_obj))
            except Exception:   # la ventana se cerró o se reconstruyó mientras conectaba
                if motor_obj is not None:
                    motor_obj.detener()

        threading.Thread(target=_hilo_inicio, daemon=True).start()

    def _post_inicio(self, ok, sesion_obj, motor_obj):
        self._conectando = False
        try:
            visible = self.winfo_exists() and self.winfo_ismapped()
        except tk.TclError:
            visible = False
        if not visible:
            # El usuario salió de la pantalla mientras conectaba: se apaga la cámara.
            if motor_obj is not None:
                motor_obj.detener()
            try:
                self.btn_control.configure(state="normal", text=traducir("sesion_ini"))
            except tk.TclError:
                pass
            return
        self.btn_control.configure(state="normal")
        if not ok or motor_obj is None:
            self.btn_control.configure(text=traducir("sesion_ini"), fg_color=color("primario"))
            self.lbl_t.configure(text=tr("Error al abrir cámara"))
            self.lbl_d.configure(text=tr("Verifica que ninguna otra aplicación esté usando la cámara y presiona Iniciar."))
            return

        self.sesion = sesion_obj
        self.motor = motor_obj
        self._final_visible = False
        self.centro_espera.place_forget()
        self.visor.place(x=6, y=6, relwidth=1, relheight=1, width=-12, height=-12)
        self.btn_control.configure(text=traducir("sesion_det"), fg_color="#E11D2E", hover_color="#B91C1C")
        self._tick()

    def _detener(self):
        if self._job:
            self.after_cancel(self._job)
            self._job = None
        if self.motor:
            self.motor.detener()
        self.motor = None
        self.sesion = None
        self._foto = None
        self._ocultar_final()
        self._pausado = False
        self.lbl_pausa.place_forget()
        self.visor.place_forget()
        self.visor.configure(image="")
        self.lbl_t.configure(text=traducir("sesion_listo"))
        self.lbl_d.configure(text=tr("Haz clic en 'Iniciar Cámara' para comenzar la detección en tiempo real."))
        self.centro_espera.place(relx=0.5, rely=0.5, anchor="center")
        self.btn_control.configure(text=traducir("sesion_ini"), fg_color=color("primario"),
                                   hover_color=color("primario_osc"))

    def _tick(self):
        self._job = None
        if not self.motor:
            return
        if not self.motor.activo:
            err = self.motor.error
            self._detener()
            if err:
                messagebox.showerror(APP_NOMBRE, f"{tr('Error en la cámara:')}\n{err}")
            return

        f = self.motor.ultimo_fotograma()
        if f is not None and f is not self._ultimo_f and not self._pausado:
            self._ultimo_f = f
            self._pintar(f)

        if self.sesion and getattr(self.sesion, "estado_final", None) and not self._final_visible:
            self._mostrar_final(self.sesion.estado_final)

        # Frecuencia suave de refresco (~33 FPS)
        self._job = self.after(30, self._tick)

    def _pintar(self, f):
        """Redimensionado con OpenCV (mucho más rápido que PIL en CPU)."""
        w = self.visor.winfo_width()
        h = self.visor.winfo_height()
        if w < 30 or h < 30:
            return
        fh, fw = f.shape[:2]
        esc = min(w / fw, h / fh)
        nw, nh = max(1, int(fw * esc)), max(1, int(fh * esc))

        redimensionado = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(redimensionado, cv2.COLOR_BGR2RGB)
        self._foto = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.visor.configure(image=self._foto)

    def _mostrar_final(self, datos):
        titulo, mensaje, botones, col = datos
        self._final_visible = True
        self.final_frame.configure(border_color=col)
        self.lbl_ft.configure(text=titulo)
        self.lbl_fm.configure(text=mensaje)
        for w in self.fila_final_btns.winfo_children():
            w.destroy()
        for texto, valor in botones:
            es_menu = valor == "menu"
            ctk.CTkButton(self.fila_final_btns, text=texto, width=150, height=40, corner_radius=12,
                          font=fuente(13, True),
                          fg_color="#334155" if es_menu else col,
                          hover_color="#475569" if es_menu else col,
                          command=lambda v=valor: self._elegir_final(v)).pack(side="left", padx=5)
        self.final_frame.place(relx=0.5, rely=0.5, anchor="center")
        self.final_frame.lift()

    def _ocultar_final(self):
        self._final_visible = False
        self.final_frame.place_forget()

    def _elegir_final(self, valor):
        if valor == "menu":
            self.app.mostrar("inicio")
            return
        self._ocultar_final()
        if self.sesion:
            self.sesion.resolver(valor)

    def al_mostrar(self):
        if self.app.ajustes.get("voz", True):
            self.sw_voz.select()
        else:
            self.sw_voz.deselect()
        self.after(250, lambda: (not self.motor and self.winfo_ismapped()) and self._iniciar())

    def al_ocultar(self):
        self._detener()

    def refrescar_tema(self):
        super().refrescar_tema()
        self.visor.configure(bg=color_actual("visor_bg"))


class PantallaAbecedarioCamara(PantallaSesionCamara):
    permite_pausa = True
    clave_sesion = "abecedario"
    glifo = "abecedario"

    def __init__(self, app):
        super().__init__(app, titulo="Reconocimiento de Abecedario (Cámara)",
                         subtitulo="Colócate frente a la cámara y realiza las letras con tu mano.")


class PantallaPalabrasCamara(PantallaSesionCamara):
    permite_pausa = True
    clave_sesion = "palabras"
    glifo = "palabras"

    def __init__(self, app):
        super().__init__(app, titulo="Reconocimiento de Palabras (Cámara)",
                         subtitulo="Realiza señas continuas para detectar y deletrear palabras completas.")

    def _extra_barra(self, barra):
        """Botones de idioma de las palabras (Español / English / Kichwa / Shuar)."""
        marco = ctk.CTkFrame(barra, fg_color="transparent")
        marco.pack(side="left", padx=(8, 0))
        self.btns_idioma_cam = {}
        for cod, nombre in IDIOMAS_PALABRAS.items():
            b = ctk.CTkButton(marco, text=nombre, width=84, height=34, corner_radius=10,
                              font=fuente(12, True),
                              command=lambda c=cod: self._elegir_idioma_palabras(c))
            b.pack(side="left", padx=3)
            self.btns_idioma_cam[cod] = b
        self._marcar_idioma_cam()

        self.sw_frases = ctk.CTkSwitch(barra, text="Modo Frase 📝", font=fuente(12),
                                       command=self._toggle_modo_frase)
        self.sw_frases.pack(side="left", padx=(12, 0))

    def _toggle_modo_frase(self):
        self.app.ajustes["modo_frase"] = bool(self.sw_frases.get())

    def _marcar_idioma_cam(self):
        actual = idioma_palabras_actual(self.app.ajustes)
        for cod, b in self.btns_idioma_cam.items():
            if cod == actual:
                b.configure(fg_color=color("primario"), hover_color=color("primario_osc"),
                            text_color=color("texto_sobre_primario"))
            else:
                b.configure(fg_color=color("celeste2"), hover_color=color("celeste"),
                            text_color=color("primario"))

    def _elegir_idioma_palabras(self, cod):
        # Se guarda en los ajustes: la cámara en marcha lo lee al instante
        self.app.ajustes["idioma_palabras"] = cod
        self._marcar_idioma_cam()

    def al_mostrar(self):
        super().al_mostrar()
        self._marcar_idioma_cam()


class PantallaFlappyCamara(PantallaSesionCamara):
    clave_sesion = "flappy"
    glifo = "juegos"

    def __init__(self, app):
        super().__init__(app, titulo="Flappy Señas (Juego)",
                         subtitulo="Usa tu dedo índice y pellizca para mantener al ave en el aire.")


class PantallaFormaPalabraCamara(PantallaSesionCamara):
    clave_sesion = "forma_palabra"
    glifo = "abecedario"

    def __init__(self, app):
        super().__init__(app, titulo="Forma la Palabra (Juego)",
                         subtitulo="Observa la palabra objetivo y deletrea cada letra con tu mano.")


class PantallaPizarraCamara(PantallaSesionCamara):
    clave_sesion = "pizarra"
    glifo = "pizarra"

    _TECLAS_PIZARRA = {
        "<Key-s>": "guardar", "<Key-S>": "guardar",
        "<Key-c>": "limpiar", "<Key-C>": "limpiar",
        "<Key-u>": "deshacer", "<Key-U>": "deshacer",
        "<Key-g>": "siguiente_figura", "<Key-G>": "siguiente_figura",
        "<Key-m>": "alternar_modo", "<Key-M>": "alternar_modo",
        "<Key-f>": "toggle_auto_fijar", "<Key-F>": "toggle_auto_fijar",
        "<Key-h>": "toggle_help", "<Key-H>": "toggle_help",
        "<Tab>": "toggle_hud",
        "<Key-plus>": "aumentar_pincel", "<Key-equal>": "aumentar_pincel",
        "<Key-minus>": "reducir_pincel", "<Key-underscore>": "reducir_pincel",
        "<Key-comma>": "reducir_borrador", "<Key-period>": "aumentar_borrador",
        "<Key-1>": "color_0", "<Key-2>": "color_1", "<Key-3>": "color_2",
        "<Key-4>": "color_3", "<Key-5>": "color_4", "<Key-6>": "color_5",
    }

    def __init__(self, app):
        super().__init__(app, titulo="Pizarra Virtual e Interactiva 3D",
                         subtitulo="Dibuja en el aire con tu dedo índice o junta ambos índices para trazar figuras 3D con medidas.")

    def _extra_barra(self, barra):
        marco = ctk.CTkFrame(barra, fg_color="transparent")
        marco.pack(side="left", padx=(6, 0))

        self.btn_modo = ctk.CTkButton(marco, text="Modo: Dibujo ✏️", width=112, height=34,
                                      corner_radius=10, font=fuente(12, True),
                                      command=lambda: self._enviar_accion("alternar_modo"))
        self.btn_modo.pack(side="left", padx=2)

        self.btn_figura = ctk.CTkButton(marco, text="Figura: Cuadrado 📐", width=132, height=34,
                                        corner_radius=10, font=fuente(12, True),
                                        command=lambda: self._enviar_accion("siguiente_figura"))
        self.btn_figura.pack(side="left", padx=2)

        self.btn_color = ctk.CTkButton(marco, text="Color: Cyan AR 🎨", width=124, height=34,
                                       corner_radius=10, font=fuente(12, True),
                                       command=lambda: self._enviar_accion("siguiente_color"))
        self.btn_color.pack(side="left", padx=2)

        self.btn_deshacer = ctk.CTkButton(marco, text="↩️", width=44, height=34,
                                          corner_radius=10, font=fuente(13, True),
                                          command=lambda: self._enviar_accion("deshacer"))
        self.btn_deshacer.pack(side="left", padx=2)

        self.btn_limpiar = ctk.CTkButton(marco, text="🗑️", width=44, height=34,
                                         corner_radius=10, font=fuente(13, True),
                                         command=lambda: self._enviar_accion("limpiar"))
        self.btn_limpiar.pack(side="left", padx=2)

        self.btn_hud = ctk.CTkButton(marco, text="👁️ Menú", width=78, height=34,
                                     corner_radius=10, font=fuente(12, True),
                                     command=lambda: self._enviar_accion("toggle_hud"))
        self.btn_hud.pack(side="left", padx=2)

        self.btn_guardar = ctk.CTkButton(marco, text="💾 PNG", width=76, height=34,
                                         corner_radius=10, font=fuente(12, True),
                                         command=lambda: self._enviar_accion("guardar"))
        self.btn_guardar.pack(side="left", padx=2)

    def _refrescar_botones(self):
        if not self.sesion or not getattr(self.sesion, "state", None):
            return
        st = self.sesion.state
        txt_modo = tr("Modo: Figuras 📐" if "FIGURA" in str(st.modo) else "Modo: Dibujo ✏️")
        self.btn_modo.configure(text=txt_modo)
        self.btn_figura.configure(text=tr(f"Figura: {st.figura.value} 📐"))
        pal = getattr(self.sesion, "_PALETTE", None)
        if pal and 0 <= st.color_idx < len(pal):
            nombre_col = pal[st.color_idx][0]
            self.btn_color.configure(text=tr(f"Color: {nombre_col} 🎨"))
        self.btn_hud.configure(text=tr("👁️ Menú" if getattr(self.sesion, "show_hud", True) else "👁️ Oculto"))

    def al_mostrar(self):
        super().al_mostrar()
        try:
            for seq, act in self._TECLAS_PIZARRA.items():
                self.app.bind(seq, lambda e, a=act: self._on_tecla_pizarra(a))
        except Exception:
            pass

    def al_ocultar(self):
        super().al_ocultar()
        try:
            for seq in self._TECLAS_PIZARRA:
                self.app.unbind(seq)
        except Exception:
            pass

    def _on_tecla_pizarra(self, accion):
        self._enviar_accion(accion)
        return "break"

    def _enviar_accion(self, nombre):
        if self.sesion:
            self.sesion.accion(nombre)
            self._refrescar_botones()

    def _alternar_modo_pizarra(self):
        self._enviar_accion("alternar_modo")


class PantallaFiltrosCamara(PantallaSesionCamara):
    clave_sesion = "filtros"
    glifo = "filtros"

    def __init__(self, app):
        super().__init__(app, titulo="Filtros AR y Espejo Mágico",
                         subtitulo="Filtros de realidad aumentada. Cierra el puño derecho para cambiar o usa ambos índices para crear el recuadro mágico.")

    def _extra_barra(self, barra):
        marco = ctk.CTkFrame(barra, fg_color="transparent")
        marco.pack(side="left", padx=(8, 0))

        filtros = ["Normal", "Desenfoque", "Neon", "Termico", "Pixelado",
                   "Sepia", "Boceto", "Granulado", "Negativo", "MotionBlur"]
        self.menu_filtros = ctk.CTkOptionMenu(marco, values=filtros, width=130, height=34,
                                              corner_radius=10, font=fuente(12, True),
                                              command=self._cambiar_filtro)
        self.menu_filtros.pack(side="left", padx=4)

        ctk.CTkButton(marco, text="⏭️ Siguiente (o Puño)", width=140, height=34,
                      corner_radius=10, font=fuente(12, True),
                      command=lambda: self._enviar_accion("siguiente_filtro")).pack(side="left", padx=4)

    def _cambiar_filtro(self, filtro_nombre):
        if self.sesion:
            self.sesion.accion(filtro_nombre)

    def _enviar_accion(self, nombre):
        if self.sesion:
            self.sesion.accion(nombre)


# ============================================================
#       PANTALLA 2: GUÍA DE ABECEDARIO (CON TARJETAS)
# ============================================================
class PantallaGuiaAbecedario(Pantalla):
    """
    Cuadrícula visual de tarjetas para cada letra.
    Cada tarjeta incluye:
      - La letra en tipografía grande y clara.
      - Espacio para la imagen de la seña.
      - Botón de audio para escuchar la pronunciación.
      - Botón para practicar con la cámara.
    """
    desplazable = True

    def __init__(self, app):
        super().__init__(app, titulo="Guía Visual del Abecedario",
                         subtitulo="Aprende y consulta la representación de cada letra del abecedario.")

    def construir(self):
        barra_herramientas = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        barra_herramientas.pack(fill="x", pady=(4, 14))

        btn_ir_cam = boton_primario(barra_herramientas, "▶ Practicar con Cámara",
                                    lambda: self.app.mostrar("cam_abecedario"), 200)
        btn_ir_cam.pack(side="right")

        self.grid_tarjetas = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        self.grid_tarjetas.pack(fill="both", expand=True)

        self._tarjetas_letras = {}
        self._imagenes_letras = {}      # letra -> (CTkImage, (ancho, alto) original)
        self._ancho_aplicado = 0
        self._job_grid = None
        self._construir_cuadricula()
        # La cuadrícula se re-acomoda sola cuando cambia el ancho de la ventana
        self.grid_tarjetas.bind("<Configure>", self._al_cambiar_ancho, add="+")

    # ---- Cuadrícula adaptable ---------------------------------------------
    # Ajustes rápidos:
    #   ANCHO_IDEAL : ancho aproximado que se busca por tarjeta (define cuántas columnas caben)
    #   MIN_COLS / MAX_COLS : mínimo y máximo de columnas
    #   ANCHO_MIN / ANCHO_MAX : límites del ancho de cada tarjeta
    #   PROPORCION : alto de la tarjeta = ancho * PROPORCION
    ANCHO_IDEAL = 250
    MIN_COLS, MAX_COLS = 3, 6
    ANCHO_MIN, ANCHO_MAX = 200, 300
    PROPORCION = 1.2

    def _construir_cuadricula(self):
        for letra in LETRAS:
            self._tarjetas_letras[letra] = self._crear_tarjeta_letra(self.grid_tarjetas, letra)
        self._distribuir(4, 220, 270)

    def _al_cambiar_ancho(self, _e=None):
        if self._job_grid:
            self.after_cancel(self._job_grid)
        self._job_grid = self.after(120, self._ajustar_cuadricula)

    def _ajustar_cuadricula(self):
        self._job_grid = None
        try:
            px = self.grid_tarjetas.winfo_width()
            try:
                esc = self.grid_tarjetas._get_widget_scaling()
            except Exception:
                esc = 1.0
            ancho = px / esc
        except tk.TclError:
            return
        if ancho < 300 or abs(ancho - self._ancho_aplicado) < 8:
            return
        self._ancho_aplicado = ancho
        cols = max(self.MIN_COLS, min(self.MAX_COLS, int(ancho // self.ANCHO_IDEAL)))
        card_w = max(self.ANCHO_MIN, min(self.ANCHO_MAX, int(ancho / cols) - 16))
        card_h = max(262, min(340, round(card_w * self.PROPORCION)))
        self._distribuir(cols, card_w, card_h)

    def _distribuir(self, cols, card_w, card_h):
        """Reparte las tarjetas en 'cols' columnas del mismo ancho, centradas en su celda."""
        for i in range(8):
            self.grid_tarjetas.grid_columnconfigure(
                i, weight=1 if i < cols else 0, uniform="letras" if i < cols else "")
        ancho_img, alto_img = card_w - 44, card_h - 130
        for idx, letra in enumerate(LETRAS):
            card = self._tarjetas_letras[letra]
            card.configure(width=card_w, height=card_h)
            card.grid(row=idx // cols, column=idx % cols, padx=8, pady=8)
            datos = self._imagenes_letras.get(letra)
            if datos:       # la imagen crece con la tarjeta y conserva su proporción
                ctk_im, (iw, ih) = datos
                k = min(ancho_img / iw, alto_img / ih)
                ctk_im.configure(size=(max(1, int(iw * k)), max(1, int(ih * k))))

    def _crear_tarjeta_letra(self, padre, letra):
        est = ESTILOS["guias"]
        card = ctk.CTkFrame(padre, width=220, height=270, corner_radius=16,
                            fg_color=est["fondo_card"], border_width=1,
                            border_color=est["borde_card"])
        card.pack_propagate(False)

        # Encabezado con la letra
        cab_letra = ctk.CTkFrame(card, height=44, corner_radius=12, fg_color=est["acento_claro"])
        cab_letra.pack(fill="x", padx=8, pady=(8, 4))
        cab_letra.pack_propagate(False)

        ctk.CTkLabel(cab_letra, text=letra, font=fuente(24, True),
                     text_color=est["texto_acento"]).pack(side="left", padx=14)

        btn_sonido = ctk.CTkButton(cab_letra, text="🔊", width=32, height=32, corner_radius=16,
                                   font=fuente(13), fg_color=est["fondo_card"],
                                   text_color=est["texto_acento"], hover_color=est["borde_card"],
                                   command=lambda l=letra: self.app.servicios.ejecutar("hablar_letra", l))
        btn_sonido.pack(side="right", padx=8)

        # Espacio para la imagen de la seña
        marco_imagen = ctk.CTkFrame(card, corner_radius=12, fg_color=color("card_bg"),
                                    border_width=1, border_color=est["borde_card"])
        marco_imagen.pack(fill="both", expand=True, padx=8, pady=4)
        marco_imagen.pack_propagate(False)

        ruta_img = self._buscar_imagen_letra(letra)
        if ruta_img:
            try:
                pil_im = Image.open(ruta_img).convert("RGBA")
                ctk_im = ctk.CTkImage(light_image=pil_im, dark_image=pil_im, size=(140, 110))
                ctk.CTkLabel(marco_imagen, text="", image=ctk_im).pack(expand=True)
                self._imagenes_letras[letra] = (ctk_im, pil_im.size)
            except Exception:
                self._crear_placeholder_imagen(marco_imagen, letra)
        else:
            self._crear_placeholder_imagen(marco_imagen, letra)

        # Pie de tarjeta con botón para practicar
        btn_practicar = ctk.CTkButton(card, text="Practicar letra", height=32, corner_radius=10,
                                      font=fuente(12, True), fg_color=est["boton"],
                                      hover_color=est["acento_osc"], text_color=est["texto_boton"],
                                      command=lambda: self.app.mostrar("cam_abecedario"))
        btn_practicar.pack(fill="x", padx=8, pady=(4, 8))

        return card

    def _crear_placeholder_imagen(self, contenedor, letra):
        c = ctk.CTkFrame(contenedor, fg_color="transparent")
        c.pack(expand=True)
        ctk.CTkLabel(c, text="📷", font=fuente(28)).pack()
        etiq_img = f"Image {letra}" if _estado_global["idioma"] == "en" else f"Imagen {letra}"
        ctk.CTkLabel(c, text=etiq_img, font=fuente(13, True),
                     text_color=color("texto")).pack()
        ctk.CTkLabel(c, text="Espacio para imagen", font=fuente(10),
                     text_color=color("texto_sub")).pack()

    def _buscar_imagen_letra(self, letra):
        posibles = [
            ASSETS / "abecedario" / f"{letra.lower()}.png",
            ASSETS / "abecedario" / f"{letra.upper()}.png",
            ASSETS / f"letra_{letra.lower()}.png",
            ASSETS / f"{letra.lower()}.png",
        ]
        for p in posibles:
            if p.exists():
                return p
        return None


# ============================================================
#       PANTALLA 3: GUÍA DE PALABRAS (CON REPRODUCTOR MP4)
# ============================================================
class PantallaGuiaPalabras(Pantalla):
    """
    Muestra la palabra de forma destacada y, debajo, un reproductor del video MP4
    explicativo. El visor se ajusta a la proporción del video (vertical u horizontal).
    """
    desplazable = False

    def __init__(self, app):
        super().__init__(app, titulo="Guía de Palabras y Frases",
                         subtitulo="Consulta palabras clave y visualiza videos explicativos de la seña.")

    def construir(self):
        self.palabra_actual = PALABRAS_CATALOGO[0]
        # Idioma de las palabras: empieza igual que la interfaz, y se cambia con los botones
        self.idioma_pal = idioma_palabras_actual(self.app.ajustes)
        self.cap_video = None
        self._job_video = None
        self._fps_video = 30.0
        self._indice_cuadro = 0
        self._t_ref = 0.0
        self._reproduciendo = False
        self._aspecto_video = None  # (ancho, alto) del video actual

        self.cuerpo.grid_columnconfigure(0, weight=1)
        self.cuerpo.grid_columnconfigure(1, weight=2)
        self.cuerpo.grid_rowconfigure(0, weight=1)

        # Panel izquierdo: catálogo de palabras seleccionables
        panel_izq = ctk.CTkFrame(self.cuerpo, corner_radius=18, fg_color=color("card_bg"),
                                 border_width=1, border_color=color("card_border"))
        panel_izq.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        ctk.CTkLabel(panel_izq, text="Palabras Comunes", font=fuente(16, True),
                     text_color=color("texto")).pack(anchor="w", padx=16, pady=(16, 8))

        # Botones de idioma de las palabras (Español / English / Kichwa / Shuar)
        fila_idiomas = ctk.CTkFrame(panel_izq, fg_color="transparent")
        fila_idiomas.pack(fill="x", padx=10, pady=(0, 8))
        fila_idiomas.grid_columnconfigure((0, 1), weight=1, uniform="idm")
        self.btns_idioma_pal = {}
        for i, (cod, nombre) in enumerate(IDIOMAS_PALABRAS.items()):
            b = ctk.CTkButton(fila_idiomas, text=nombre, height=32, corner_radius=10,
                              font=fuente(12, True),
                              command=lambda c=cod: self._cambiar_idioma_palabras(c))
            b.grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=3)
            self.btns_idioma_pal[cod] = b
        self._marcar_idioma_pal()

        self.scroll_palabras = ctk.CTkScrollableFrame(panel_izq, fg_color="transparent",
                                                      scrollbar_button_color=GP_SUAVE_HOVER,
                                                      scrollbar_button_hover_color=GP_BOTON)
        self.scroll_palabras.pack(fill="both", expand=True, padx=10, pady=(0, 12))

        self.btns_palabras = {}
        for item in PALABRAS_CATALOGO:
            p = item["palabra"]
            b = ctk.CTkButton(self.scroll_palabras, text=f"  {self._nom(p)}", anchor="w", height=38,
                              corner_radius=10, font=fuente(13), fg_color="transparent",
                              text_color=color("texto"), hover_color=color("card_bg_h"),
                              command=lambda it=item: self._seleccionar_palabra(it))
            b.pack(fill="x", pady=2)
            self.btns_palabras[p] = b

        # Panel derecho: visor destacado + reproductor de video MP4
        panel_der = ctk.CTkFrame(self.cuerpo, corner_radius=18, fg_color=color("card_bg"),
                                 border_width=1, border_color=color("card_border"))
        panel_der.grid(row=0, column=1, sticky="nsew")

        cab_palabra = ctk.CTkFrame(panel_der, fg_color="transparent")
        cab_palabra.pack(fill="x", padx=24, pady=(18, 8))

        self.lbl_palabra_destacada = ctk.CTkLabel(cab_palabra, text=self._nom(self.palabra_actual["palabra"]).upper(),
                                                  font=fuente(32, True), text_color=GP_TEXTO)
        self.lbl_palabra_destacada.pack(side="left")

        self.btn_voz_palabra = ctk.CTkButton(cab_palabra, text="🔊 Escuchar", width=110, height=36,
                                             corner_radius=12, font=fuente(13, True),
                                             fg_color=GP_SUAVE, text_color=GP_TEXTO,
                                             hover_color=GP_SUAVE_HOVER, command=self._pronunciar)
        self.btn_voz_palabra.pack(side="left", padx=16)

        btn_practicar = boton_primario(cab_palabra, "📷 Practicar en Cámara",
                                       lambda: self.app.mostrar("cam_palabras"), 180)
        btn_practicar.configure(fg_color=GP_BOTON, hover_color=GP_BOTON_HOVER, text_color=GP_SOBRE_BOTON)
        btn_practicar.pack(side="right")

        self.lbl_desc_palabra = ctk.CTkLabel(panel_der, text=self.palabra_actual["desc"],
                                             font=fuente(13), text_color=color("texto_sub"), anchor="w")
        self.lbl_desc_palabra.pack(anchor="w", padx=24, pady=(0, 10))

        # Contenedor del video MP4 (mismo color que la tarjeta)
        self.contenedor_video = ctk.CTkFrame(panel_der, corner_radius=16, fg_color=color("card_bg"))
        self.contenedor_video.pack(fill="both", expand=True, padx=24, pady=6)

        # Label visor: su tamaño se ajusta a la proporción del video
        self.visor_video = tk.Label(self.contenedor_video, bg=color_actual("card_bg"), bd=0)
        self.contenedor_video.bind("<Configure>", lambda e: self._ajustar_visor())

        # Placeholder cuando no hay video cargado
        self.placeholder_video = ctk.CTkFrame(self.contenedor_video, fg_color="transparent")
        self.placeholder_video.place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(self.placeholder_video, text="🎬", font=fuente(38)).pack()
        self.lbl_ph_video = ctk.CTkLabel(self.placeholder_video, text="Video no disponible",
                                         font=fuente(18, True), text_color="white")
        self.lbl_ph_video.pack(pady=(6, 2))
        ctk.CTkLabel(self.placeholder_video,
                     text="Pronto se agregará el video demostrativo de esta seña.",
                     font=fuente(12), text_color="#94A3B8").pack()

        # Barra de controles de reproducción de video
        barra_video = ctk.CTkFrame(panel_der, fg_color="transparent")
        barra_video.pack(fill="x", padx=24, pady=(8, 16))

        self.btn_play_video = ctk.CTkButton(barra_video, text=tr("▶ Reproducir"), width=120, height=36,
                                            corner_radius=10, font=fuente(13, True),
                                            fg_color=GP_BOTON, hover_color=GP_BOTON_HOVER, text_color=GP_SOBRE_BOTON,
                                            command=self._toggle_reproduccion)
        self.btn_play_video.pack(side="left", padx=(0, 8))

        self.btn_reiniciar_video = ctk.CTkButton(barra_video, text="🔁 Repetir", width=90, height=36,
                                                 corner_radius=10, font=fuente(13, True),
                                                 fg_color=GP_SUAVE, text_color=GP_TEXTO,
                                                 hover_color=GP_SUAVE_HOVER, command=self._reiniciar_video)
        self.btn_reiniciar_video.pack(side="left", padx=4)

        self._seleccionar_palabra(self.palabra_actual)

    def _nom(self, palabra):
        """Palabra en el idioma elegido con los botones de la guía."""
        return nombre_palabra(palabra, self.idioma_pal)

    def _marcar_idioma_pal(self):
        for cod, b in self.btns_idioma_pal.items():
            if cod == self.idioma_pal:
                b.configure(fg_color=GP_BOTON, hover_color=GP_BOTON_HOVER,
                            text_color=GP_SOBRE_BOTON)
            else:
                b.configure(fg_color=GP_SUAVE, hover_color=GP_SUAVE_HOVER,
                            text_color=GP_TEXTO)

    def _cambiar_idioma_palabras(self, cod):
        """Cambia solo las palabras (lista, palabra destacada y textos del video)."""
        if cod == self.idioma_pal:
            return
        self.idioma_pal = cod
        self.app.ajustes["idioma_palabras"] = cod
        self._marcar_idioma_pal()
        for item in PALABRAS_CATALOGO:
            p = item["palabra"]
            self.btns_palabras[p].configure(text=f"  {self._nom(p)}")
        self._actualizar_textos_palabra()

    def _actualizar_textos_palabra(self):
        item = self.palabra_actual
        p = item["palabra"]
        desc = f"{tr('Categoría')}: {tr(item['categoria'])}  •  {tr(item['desc'])}"
        nota = NOTAS_PALABRAS.get((self.idioma_pal, p))
        if nota:
            desc += f"  •  ({nota})"
        self.lbl_palabra_destacada.configure(text=self._nom(p).upper())
        self.lbl_desc_palabra.configure(text=desc)
        self.lbl_ph_video.configure(text=f"{tr('Video no disponible')}: '{self._nom(p)}'")

    def _seleccionar_palabra(self, item):
        self._detener_video()
        self.palabra_actual = item
        p = item["palabra"]
        self._actualizar_textos_palabra()

        for k, b in self.btns_palabras.items():
            if k == p:
                b.configure(fg_color=GP_SUAVE, text_color=GP_TEXTO, font=fuente(13, True))
            else:
                b.configure(fg_color="transparent", text_color=color("texto"), font=fuente(13))

        # Intentar cargar video automático de assets/videos/palabra.mp4
        ruta_auto = self._buscar_video_palabra(p)
        if ruta_auto:
            self._abrir_video(str(ruta_auto))
        else:
            self._mostrar_placeholder()

    def _buscar_video_palabra(self, palabra):
        # Se quitan los acentos: "Sí" -> "si", "Perdón" -> "perdon" (así coincide con si.mp4)
        sin_acentos = "".join(c for c in unicodedata.normalize("NFD", palabra)
                              if unicodedata.category(c) != "Mn")
        nombre_limpio = sin_acentos.lower().replace(" ", "_")
        definido = (VIDEOS_PALABRAS.get(palabra) or VIDEOS_PALABRAS.get(palabra.lower())
                    or VIDEOS_PALABRAS.get(nombre_limpio))
        if definido:
            ruta = Path(definido)
            if not ruta.is_absolute():
                ruta = ASSETS / "videos" / definido
            if ruta.exists():
                return ruta
        candidatos = [
            ASSETS / "videos" / f"{nombre_limpio}.mp4",
            ASSETS / f"{nombre_limpio}.mp4",
            BASE_DIR / f"{nombre_limpio}.mp4",
        ]
        for c in candidatos:
            if c.exists():
                return c
        return None

    def _ajustar_visor(self):
        """Dimensiona el visor con la proporción del video y lo centra en el contenedor."""
        if not self._aspecto_video or not self.cap_video:
            return
        cw = self.contenedor_video.winfo_width()
        ch = self.contenedor_video.winfo_height()
        if cw < 20 or ch < 20:
            return
        fw, fh = self._aspecto_video
        esc = min(cw / fw, ch / fh)
        nw, nh = max(1, int(fw * esc)), max(1, int(fh * esc))
        self.visor_video.place(relx=0.5, rely=0.5, anchor="center", width=nw, height=nh)

    def _abrir_video(self, ruta_archivo):
        self._detener_video()
        self.cap_video = cv2.VideoCapture(ruta_archivo)
        if not self.cap_video.isOpened():
            self.cap_video = None
            self._mostrar_placeholder()
            return

        # Reproducción sincronizada con el reloj: se respetan los FPS reales del video
        fps = self.cap_video.get(cv2.CAP_PROP_FPS)
        self._fps_video = fps if 5 <= fps <= 120 else 30.0
        self._aspecto_video = (
            int(self.cap_video.get(cv2.CAP_PROP_FRAME_WIDTH)) or 16,
            int(self.cap_video.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 9,
        )
        self._indice_cuadro = 0
        self._t_ref = time.perf_counter()

        self.placeholder_video.place_forget()
        self._reproduciendo = True
        self._ajustar_visor()
        self.update_idletasks()  # para que winfo_width() ya tenga el tamaño correcto
        self.btn_play_video.configure(text=tr("⏸ Pausar"))
        self._ciclo_video()

    def _ciclo_video(self):
        self._job_video = None
        if not self.cap_video or not self._reproduciendo:
            return

        ahora = time.perf_counter()
        objetivo = int((ahora - self._t_ref) * self._fps_video)
        pendientes = objetivo - self._indice_cuadro

        if pendientes <= 0:
            # Aún no toca el siguiente cuadro: esperar lo justo
            falta = (self._indice_cuadro / self._fps_video) - (ahora - self._t_ref)
            self._job_video = self.after(max(1, int(falta * 1000)), self._ciclo_video)
            return

        # Si la ventana se atrasó, se saltan cuadros para no ir en cámara lenta
        if pendientes > 6:
            self._t_ref = ahora - (self._indice_cuadro / self._fps_video)
            pendientes = 1
        for _ in range(pendientes - 1):
            self.cap_video.grab()
        ok, frame = self.cap_video.read()
        self._indice_cuadro += pendientes

        if not ok:
            # Bucle automático del video explicativo
            self.cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._indice_cuadro = 0
            self._t_ref = time.perf_counter()
            ok, frame = self.cap_video.read()
            if not ok:
                return

        w = self.visor_video.winfo_width()
        h = self.visor_video.winfo_height()
        if w > 20 and h > 20:
            fh, fw = frame.shape[:2]
            esc = min(w / fw, h / fh)
            nw, nh = max(1, int(fw * esc)), max(1, int(fh * esc))
            interp = cv2.INTER_AREA if esc < 1 else cv2.INTER_LINEAR
            res = cv2.resize(frame, (nw, nh), interpolation=interp)
            rgb = cv2.cvtColor(res, cv2.COLOR_BGR2RGB)
            self._foto_v = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.visor_video.configure(image=self._foto_v)

        self._job_video = self.after(1, self._ciclo_video)

    def _toggle_reproduccion(self):
        if not self.cap_video:
            return
        self._reproduciendo = not self._reproduciendo
        if self._reproduciendo:
            self._t_ref = time.perf_counter() - (self._indice_cuadro / self._fps_video)
            self.btn_play_video.configure(text=tr("⏸ Pausar"))
            self._ciclo_video()
        else:
            self.btn_play_video.configure(text=tr("▶ Reproducir"))

    def _reiniciar_video(self):
        if self.cap_video:
            self.cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._indice_cuadro = 0
            self._t_ref = time.perf_counter()
            if not self._reproduciendo:
                self._toggle_reproduccion()

    def _detener_video(self):
        if self._job_video:
            self.after_cancel(self._job_video)
            self._job_video = None
        self._reproduciendo = False
        if self.cap_video:
            self.cap_video.release()
            self.cap_video = None
        self._aspecto_video = None

    def _mostrar_placeholder(self):
        self.visor_video.place_forget()
        self.visor_video.configure(image="")
        self.placeholder_video.place(relx=0.5, rely=0.5, anchor="center")
        self.btn_play_video.configure(text=tr("▶ Reproducir"))

    def _pronunciar(self):
        self.app.servicios.ejecutar("hablar", self._nom(self.palabra_actual["palabra"]), idioma=self.idioma_pal)

    def al_mostrar(self):
        # Si el idioma se cambió en la cámara de palabras, la guía lo sigue
        self._cambiar_idioma_palabras(idioma_palabras_actual(self.app.ajustes))

    def al_ocultar(self):
        self._detener_video()

    def refrescar_tema(self):
        super().refrescar_tema()
        self.visor_video.configure(bg=color_actual("card_bg"))


# ============================================================
#       PANTALLA 4: INSTRUCCIONES GENERALES DE USO
# ============================================================
class PantallaInstrucciones(Pantalla):
    desplazable = True

    PASOS = [
        (1, "Prepara tu iluminación",
         "Ubícate en un entorno con buena luz natural o artificial frontal. Evita ventanas a tu espalda (contraluz).",
         "💡"),
        (2, "Posición de tu mano",
         "Coloca tu mano a una distancia de 50 cm a 1 metro de la cámara. Procura mantener la palma centrada y visible.",
         "✋"),
        (3, "Elige el modo adecuado",
         "Usa la sección Abecedario para letras aisladas, Palabras para vocabulario continuo y Juegos para ejercitar la memoria.",
         "🎯"),
        (4, "Practica con calma",
         "Realiza cada gesto de forma fluida y mantén la seña durante medio segundo para permitir que la IA confirme la detección.",
         "🚀"),
    ]

    def __init__(self, app):
        super().__init__(app, titulo="Instrucciones Generales de Uso",
                         subtitulo="Sigue estos pasos y recomendaciones para obtener la máxima precisión con el sistema.")

    def construir(self):
        grid = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        grid.pack(fill="both", expand=True, pady=8)
        grid.grid_columnconfigure((0, 1), weight=1, uniform="p")

        for i, (num, tit, desc, icono) in enumerate(self.PASOS):
            est = ESTILOS["guias"]
            c = ctk.CTkFrame(grid, corner_radius=18, fg_color=est["fondo_card"],
                             border_width=1, border_color=est["borde_card"])
            c.grid(row=i // 2, column=i % 2, sticky="nsew", padx=10, pady=10)

            fila_cab = ctk.CTkFrame(c, fg_color="transparent")
            fila_cab.pack(fill="x", padx=18, pady=(18, 8))

            ctk.CTkLabel(fila_cab, text=str(num), width=38, height=38, corner_radius=19,
                         fg_color=est["boton"], text_color=est["texto_boton"],
                         font=fuente(16, True)).pack(side="left")

            ctk.CTkLabel(fila_cab, text=f"  {icono}", font=fuente(20)).pack(side="left")

            ctk.CTkLabel(c, text=tit, font=fuente(16, True),
                         text_color=color("texto"), anchor="w").pack(anchor="w", padx=18, pady=(4, 4))

            ctk.CTkLabel(c, text=desc, font=fuente(13), text_color=color("texto_sub"),
                         wraplength=340, justify="left", anchor="w").pack(anchor="w", padx=18, pady=(0, 18))


# ============================================================
#       PANTALLA 5: INSTRUCCIONES PARA JUEGOS
# ============================================================
class PantallaInstruccionesJuegos(Pantalla):
    """Explica paso a paso el funcionamiento y las reglas de los juegos disponibles."""
    desplazable = True

    def __init__(self, app):
        super().__init__(app, titulo="Instrucciones de Juegos Interactivos",
                         subtitulo="Aprende la dinámica de cada juego para practicar y divertirte.")

    def construir(self):
        # Selector de juego (pestañas)
        cab_tabs = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        cab_tabs.pack(fill="x", pady=(4, 16))

        self.btn_tab_flappy = ctk.CTkButton(cab_tabs, text="🐦 Flappy Señas", width=170, height=40,
                                            corner_radius=12, font=fuente(14, True),
                                            fg_color=color("primario"), hover_color=color("primario_osc"),
                                            text_color=color("texto_sobre_primario"),
                                            command=lambda: self._cambiar_juego("flappy"))
        self.btn_tab_flappy.pack(side="left", padx=(0, 10))

        self.btn_tab_forma = ctk.CTkButton(cab_tabs, text="🔡 Forma la Palabra", width=180, height=40,
                                           corner_radius=12, font=fuente(14, True),
                                           fg_color=color("celeste2"), text_color=color("primario"),
                                           hover_color=color("celeste"),
                                           command=lambda: self._cambiar_juego("forma"))
        self.btn_tab_forma.pack(side="left")

        # Contenedor dinámico de instrucciones
        self.contenedor_info = ctk.CTkFrame(self.cuerpo, fg_color="transparent")
        self.contenedor_info.pack(fill="both", expand=True)

        self._mostrar_instrucciones_flappy()

    def _cambiar_juego(self, tipo):
        if tipo == "flappy":
            self.btn_tab_flappy.configure(fg_color=color("primario"), text_color=color("texto_sobre_primario"))
            self.btn_tab_forma.configure(fg_color=color("celeste2"), text_color=color("primario"))
            self._mostrar_instrucciones_flappy()
        else:
            self.btn_tab_forma.configure(fg_color=color("primario"), text_color=color("texto_sobre_primario"))
            self.btn_tab_flappy.configure(fg_color=color("celeste2"), text_color=color("primario"))
            self._mostrar_instrucciones_forma()

    def _mostrar_instrucciones_flappy(self):
        for w in self.contenedor_info.winfo_children():
            w.destroy()

        banner = ctk.CTkFrame(self.contenedor_info, corner_radius=18, fg_color=color("card_bg"),
                              border_width=1, border_color=color("card_border"))
        banner.pack(fill="x", pady=(0, 14))

        fila = ctk.CTkFrame(banner, fg_color="transparent")
        fila.pack(fill="x", padx=20, pady=16)

        ctk.CTkLabel(fila, text="🐦", font=fuente(34)).pack(side="left", padx=(0, 14))
        info = ctk.CTkFrame(fila, fg_color="transparent")
        info.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(info, text="FLAPPY SEÑAS - Control Gestual", font=fuente(18, True),
                     text_color=color("texto")).pack(anchor="w")
        ctk.CTkLabel(info, text="Controla el vuelo del ave con tu mano frente a la cámara y supera cada obstáculo.",
                     font=fuente(13), text_color=color("texto_sub")).pack(anchor="w")

        boton_primario(fila, "▶ Jugar Flappy Ahora", lambda: self.app.mostrar("flappy"), 190).pack(side="right")

        pasos_flappy = [
            (1, "Detección de la Mano",
             "Ubica tu mano a distancia media de la cámara asegurando que tu dedo índice esté visible.", "✋"),
            (2, "Subir o Bajar",
             "Mueve tu mano hacia arriba o abajo en el encuadre para guiar la altitud de vuelo del ave.", "⬆⬇"),
            (3, "Impulso Especial (Aleteo)",
             "Junta las yemas de tu dedo índice y pulgar (gesto de pellizco) para dar un aleteo y ganar impulso.", "👌"),
            (4, "Esquivar Tuberías",
             "Pasa con precisión por el centro de las aberturas entre tuberías para sumar puntos y batir tu récord.", "⭐"),
        ]
        self._pintar_pasos(pasos_flappy)

    def _mostrar_instrucciones_forma(self):
        for w in self.contenedor_info.winfo_children():
            w.destroy()

        banner = ctk.CTkFrame(self.contenedor_info, corner_radius=18, fg_color=color("card_bg"),
                              border_width=1, border_color=color("card_border"))
        banner.pack(fill="x", pady=(0, 14))

        fila = ctk.CTkFrame(banner, fg_color="transparent")
        fila.pack(fill="x", padx=20, pady=16)

        ctk.CTkLabel(fila, text="🔡", font=fuente(34)).pack(side="left", padx=(0, 14))
        info = ctk.CTkFrame(fila, fg_color="transparent")
        info.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(info, text="FORMA LA PALABRA - Deletreo Interactivo", font=fuente(18, True),
                     text_color=color("texto")).pack(anchor="w")
        ctk.CTkLabel(info, text="Deletrea palabras letra por letra realizando las señas correspondientes en orden.",
                     font=fuente(13), text_color=color("texto_sub")).pack(anchor="w")

        boton_primario(fila, "▶ Jugar Ahora", lambda: self.app.mostrar("forma_palabra"), 190).pack(side="right")

        pasos_forma = [
            (1, "Observa la Palabra",
             "El juego mostrará la palabra objetivo y resaltará en color verde la letra actual requerida.", "👀"),
            (2, "Realiza la Seña",
             "Haz la seña correspondiente a la letra indicada frente a la cámara de manera clara.", "🤟"),
            (3, "Confirmación Automática",
             "Al detectar la seña correcta, la casilla se completará y el sistema avanzará a la siguiente letra.", "✅"),
            (4, "Completar y Pronunciación",
             "Al completar la palabra entera, la voz de Kine Sign la pronunciará en voz alta y ganarás la ronda.", "🎉"),
        ]
        self._pintar_pasos(pasos_forma)

    def _pintar_pasos(self, pasos):
        """Dibuja la cuadrícula de pasos (compartida por los dos juegos)."""
        grid = ctk.CTkFrame(self.contenedor_info, fg_color="transparent")
        grid.pack(fill="both", expand=True)
        grid.grid_columnconfigure((0, 1), weight=1, uniform="p")

        for i, (num, tit, desc, ico) in enumerate(pasos):
            est = ESTILOS["guias"]
            c = ctk.CTkFrame(grid, corner_radius=16, fg_color=est["fondo_card"],
                             border_width=1, border_color=est["borde_card"])
            c.grid(row=i // 2, column=i % 2, sticky="nsew", padx=8, pady=8)

            cab = ctk.CTkFrame(c, fg_color="transparent")
            cab.pack(fill="x", padx=16, pady=(16, 6))
            ctk.CTkLabel(cab, text=str(num), width=34, height=34, corner_radius=17,
                         fg_color=est["boton"], text_color=est["texto_boton"], font=fuente(15, True)).pack(side="left")
            ctk.CTkLabel(cab, text=f"  {ico}", font=fuente(18)).pack(side="left")

            ctk.CTkLabel(c, text=tit, font=fuente(15, True), text_color=color("texto")).pack(anchor="w", padx=16)
            ctk.CTkLabel(c, text=desc, font=fuente(12), text_color=color("texto_sub"),
                         wraplength=340, justify="left").pack(anchor="w", padx=16, pady=(4, 16))
        traducir_arbol(self.contenedor_info)


# ============================================================
#       PANTALLA 7: CONFIGURACIÓN
# ============================================================
class PantallaConfiguracion(Pantalla):
    desplazable = True

    def __init__(self, app):
        super().__init__(app, titulo="Configuración del Sistema",
                         subtitulo="Personaliza la apariencia y el idioma de la interfaz.")

    def construir(self):
        def fila(titulo, desc):
            f = caja(self.cuerpo)
            f.pack(fill="x", pady=6)
            t = ctk.CTkFrame(f, fg_color="transparent")
            t.pack(side="left", padx=20, pady=14)
            ctk.CTkLabel(t, text=titulo, font=fuente(15, True), text_color=color("texto")).pack(anchor="w")
            ctk.CTkLabel(t, text=desc, font=fuente(12), text_color=color("texto_sub")).pack(anchor="w")
            return f

        # Modo Oscuro / Claro
        f_modo = fila("Tema Visual (Modo Oscuro / Claro)",
                      "Alterna entre una apariencia clara de alto contraste o tema oscuro descansado.")
        self.sw_oscuro = ctk.CTkSwitch(f_modo, text="", progress_color=color("primario"),
                                       command=self._toggle_tema)
        self.sw_oscuro.pack(side="right", padx=20)

        # Idioma
        f_idioma = fila("Idioma de la Interfaz", "Cambia el idioma de los menús y de la interfaz.")
        self.om_idioma = ctk.CTkOptionMenu(f_idioma, values=list(IDIOMAS.values()), width=130,
                                           fg_color=color("primario"), button_color=color("primario_osc"),
                                           command=self._cambiar_idioma)
        self.om_idioma.pack(side="right", padx=20)

    def _toggle_tema(self):
        nuevo = "dark" if self.sw_oscuro.get() else "light"
        self.app.cambiar_tema(nuevo)

    def _cambiar_idioma(self, val):
        idm = next((c for c, n in IDIOMAS.items() if n == val), "es")
        self.app.cambiar_idioma(idm)

    def al_mostrar(self):
        if _estado_global["tema"] == "dark":
            self.sw_oscuro.select()
        else:
            self.sw_oscuro.deselect()
        self.om_idioma.set(IDIOMAS.get(_estado_global["idioma"], "Español"))


# ============================================================
#       PANTALLA 8: ACERCA DE
# ============================================================
class PantallaAcerca(Pantalla):
    def __init__(self, app):
        super().__init__(app, titulo="Acerca de Kine Sign",
                         subtitulo="Información del proyecto y equipo de desarrollo.")

    def construir(self):
        c = caja(self.cuerpo, corner_radius=22)
        c.pack(expand=True, padx=40, pady=20, ipadx=50, ipady=16)

        ctk.CTkLabel(c, text="", image=cargar_imagen("logo3.png", (90, 90), glifo=("pizarra", "#0A6CF1"))).pack(pady=(16, 6))

        wordmark(c, 36).pack()
        ctk.CTkLabel(c, text="BARRIER-FREE SIGN LANGUAGE AI", font=fuente(12, True),
                     text_color=color("texto_sub")).pack(pady=(2, 6))

        ctk.CTkLabel(c, text=f"Versión de Software: {APP_VERSION}", font=fuente(13),
                     text_color=color("primario")).pack(pady=4)

        ctk.CTkLabel(c, text="\"Aprende, comunica, conecta.\nLa tecnología también habla lengua de señas.\"",
                     font=fuente(13, True), text_color=color("texto"), justify="center").pack(pady=10)

        ctk.CTkLabel(c, text="Equipo de Desarrollo:", font=fuente(14, True),
                     text_color=color("primario")).pack(pady=(8, 4))

        marco_nombres = ctk.CTkFrame(c, fg_color="transparent")
        marco_nombres.pack(pady=(0, 16))
        for nombre in CREADO_POR:
            ctk.CTkLabel(marco_nombres, text=f"•  {nombre}", font=fuente(13),
                         text_color=color("texto")).pack(anchor="w", pady=1)


# ============================================================
#       VENTANA PRINCIPAL Y MENÚ LATERAL
# ============================================================
class App(ctk.CTk):
    """
    Ventana principal de la aplicación.
      - Pantalla Inicio: centro de acceso a cámaras, pizarra, filtros y juegos.
      - Menú lateral izquierdo: ayuda, instrucciones, guía de abecedario y palabras.
    """
    def __init__(self):
        super().__init__(fg_color="#FFFFFF")  # arranca en blanco (la intro lo cubre)
        self.title(APP_NOMBRE)
        resolver_familia()

        # Ajuste de tamaño y centrado de ventana
        ancho = max(1180, min(1440, self.winfo_screenwidth() - 60))
        alto = max(720, min(860, self.winfo_screenheight() - 90))
        x = max(0, (self.winfo_screenwidth() - ancho) // 2)
        y = max(0, (self.winfo_screenheight() - alto) // 2 - 20)
        self.geometry(f"{ancho}x{alto}+{x}+{y}")
        self.minsize(1120, 720)

        # Fondo nativo para evitar destellos negros durante transiciones
        self.config(bg="#FFFFFF")

        ico = ASSETS / "app.ico"
        if ico.exists():
            self.after(200, lambda: self._poner_icono(ico))

        self.servicios = Servicios()
        self.ajustes = {"voz": True, "camara": "auto", "confianza": 0.7, "idioma": "es"}
        self.actual = None
        self.botones_nav = {}
        self.estadisticas = Estadisticas()

        # Grid principal (columna 0: menú lateral, columna 1: contenido)
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)

        self.pantallas = {}
        self.protocol("WM_DELETE_WINDOW", self.al_cerrar)
        self.bind("<Escape>", lambda e: self.mostrar("inicio"))
        self.bind("<space>", self._atajo_espacio)

        # Intro en vídeo (misma ventana) mientras la interfaz se construye por fases
        self.intro = None
        ruta_intro = BASE_DIR / "intro.mp4"
        if ruta_intro.exists():
            self.intro = IntroVideo(self, ruta_intro, tam=(ancho, alto), fade_ms=500,
                                    al_terminar=self._iniciar_resto)
            self._fases = self._fases_construccion(completo=False)
            self.after(60, self._paso_construccion)
            self.intro.iniciar()
        else:
            self._construir_interfaz()
            self._finalizar_construccion()

    def _clases_pantallas(self):
        return (
            ("inicio", PantallaInicio),
            ("cam_abecedario", PantallaAbecedarioCamara),
            ("cam_palabras", PantallaPalabrasCamara),
            ("cam_pizarra", PantallaPizarraCamara),
            ("cam_filtros", PantallaFiltrosCamara),
            ("flappy", PantallaFlappyCamara),
            ("forma_palabra", PantallaFormaPalabraCamara),
            ("guia_abecedario", PantallaGuiaAbecedario),
            ("guia_palabras", PantallaGuiaPalabras),
            ("instrucciones", PantallaInstrucciones),
            ("instrucciones_juegos", PantallaInstruccionesJuegos),
            ("configuracion", PantallaConfiguracion),
            ("acerca", PantallaAcerca),
        )

    def _crear_pantalla(self, nombre):
        if nombre not in self.pantallas:
            self.pantallas[nombre] = dict(self._clases_pantallas())[nombre](self)
        return self.pantallas[nombre]

    def _fases_construccion(self, completo=True):
        """Construye la interfaz por partes. completo=False: solo lo necesario para
        la primera vista (barras + Inicio); el resto se crea después de la intro."""
        self.pantallas = {}
        self._crear_barra_superior(); yield
        self._crear_menu_lateral(); yield

        self.contenedor = ctk.CTkFrame(self, fg_color=color("fondo"), corner_radius=0)
        self.contenedor.grid(row=1, column=1, sticky="nsew"); yield

        for nombre, _ in self._clases_pantallas():
            if completo or nombre == "inicio":
                self._crear_pantalla(nombre)
                yield
        traducir_arbol(self)

    def _fases_resto(self):
        for nombre, _ in self._clases_pantallas():
            if nombre not in self.pantallas:
                traducir_arbol(self._crear_pantalla(nombre))
                yield

    def _iniciar_resto(self):
        """Termina la intro -> crea poco a poco las pantallas que faltan."""
        self._resto = self._fases_resto()
        self.after(80, self._paso_resto)

    def _paso_resto(self):
        try:
            next(self._resto)
        except StopIteration:
            return
        self.after(25, self._paso_resto)

    def _construir_interfaz(self):
        for _ in self._fases_construccion():
            pass

    def _paso_construccion(self):
        try:
            next(self._fases)
        except StopIteration:
            self._finalizar_construccion()
            return
        if self.intro:
            self.intro.lift()  # los widgets nuevos se crean encima: volver a subir la intro
        self.after(1, self._paso_construccion)

    def _finalizar_construccion(self):
        self.configure(fg_color=color("fondo"))
        self.config(bg=color_actual("fondo"))
        self.mostrar("inicio")
        if self.intro:
            self.intro.lift()
            self.intro.marcar_listo()  # la transición arranca cuando acabe el vídeo

    def _reconstruir_interfaz(self, destino):
        """Vuelve a crear menús y pantallas (así el cambio de idioma se ve en todo)."""
        for p in self.pantallas.values():
            try:
                p.al_ocultar()
            except Exception:
                pass
        for w in (self.top, self.lat, self.contenedor):
            w.destroy()
        self.botones_nav = {}
        self.actual = None
        self._construir_interfaz()
        self.mostrar(destino)

    def al_cerrar(self):
        if getattr(self, "intro", None):
            self.intro.detener()
        for p in self.pantallas.values():
            p.al_ocultar()
        self.servicios.ejecutar("cerrar_voz")
        self.destroy()

    def _poner_icono(self, ruta):
        try:
            self.iconbitmap(str(ruta))
        except tk.TclError:
            pass

    # ---- Barra superior
    def _crear_barra_superior(self):
        """Franja superior: marca a la izquierda y la frase "Aprende, comunica, conecta." al centro."""
        self.top = ctk.CTkFrame(self, height=40, corner_radius=0, fg_color=color("lateral"),
                                border_width=1, border_color=color("borde"))
        self.top.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.top.pack_propagate(False)

        izq = ctk.CTkFrame(self.top, fg_color="transparent")
        izq.pack(side="left", padx=14)
        ctk.CTkLabel(izq, text="", image=cargar_imagen("logo3.png", (24, 24), glifo=("pizarra", "#0A6CF1"))).pack(side="left")
        ctk.CTkLabel(izq, text=f"  {APP_NOMBRE} Desktop", font=fuente(14, True),
                     text_color=color("texto")).pack(side="left")
        ctk.CTkLabel(izq, text=f"  {traducir('plataforma')} {APP_VERSION}  ", font=fuente(11, True),
                     fg_color=color("celeste2"), text_color=color("primario"),
                     corner_radius=9, height=22).pack(side="left", padx=10)

        centro = ctk.CTkFrame(self.top, fg_color="transparent")
        centro.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(centro, text=tr("Aprende, comunica, conecta."), font=fuente(12),
                     text_color=color("texto_sub")).pack(side="left")
        for col in ("#001F54", "#0077B6", "#FFB703"):
            ctk.CTkFrame(centro, width=30, height=3, corner_radius=0, fg_color=col
                         ).pack(side="left", pady=(2, 0), padx=(10 if col == "#001F54" else 0, 0))

    # ---- Menú lateral
    def _crear_menu_lateral(self):
        self.lat = ctk.CTkFrame(self, width=256, corner_radius=0, fg_color=color("lateral"),
                                border_width=1, border_color=color("borde"))
        self.lat.grid(row=1, column=0, sticky="nsew")
        self.lat.grid_propagate(False)
        self.lat.pack_propagate(False)

        # Logotipo / marca
        marca = ctk.CTkFrame(self.lat, fg_color="transparent")
        marca.pack(fill="x", padx=16, pady=(16, 8))

        tile = ctk.CTkFrame(marca, width=44, height=44, corner_radius=12, fg_color=color("card_bg"),
                            border_width=1, border_color=color("card_border"))
        tile.pack(side="left")
        tile.pack_propagate(False)
        ctk.CTkLabel(tile, text="", image=cargar_imagen("logo3.png", (30, 30), glifo=("pizarra", "#0A6CF1"))).pack(expand=True)

        bloque = ctk.CTkFrame(marca, fg_color="transparent")
        bloque.pack(side="left", padx=10)
        wordmark(bloque, 20).pack(anchor="w")
        ctk.CTkLabel(bloque, text=APP_MARCA, font=fuente(10, True),
                     text_color=color("primario")).pack(anchor="w")

        menu = ctk.CTkFrame(self.lat, fg_color="transparent")
        menu.pack(fill="x", padx=10, pady=(6, 0))

        # 1. Inicio y modos de cámara
        self._item_nav(menu, "inicio", "🏠  Inicio")
        self._item_nav(menu, "cam_palabras", "💬  Modo Palabras")
        self._item_nav(menu, "cam_abecedario", "🔤  Modo Abecedario")
        self._item_nav(menu, "cam_pizarra", "🎨  Pizarra Virtual 3D")
        self._item_nav(menu, "cam_filtros", "✨  Filtros AR")

        # 2. Ayuda y aprendizaje
        ctk.CTkLabel(menu, text=espaciar(traducir("nav_seccion_ayuda")), font=fuente(10, True),
                     text_color=color("seccion"), anchor="w").pack(anchor="w", padx=10, pady=(16, 4))

        self._item_nav(menu, "instrucciones", "💡  Instrucciones Generales")
        self._item_nav(menu, "guia_abecedario", "🔤  Guía Abecedario")
        self._item_nav(menu, "guia_palabras", "🎬  Guía de Palabras")
        self._item_nav(menu, "instrucciones_juegos", "🎮  Instrucciones Juegos")

        # 3. Sistema y ajustes
        ctk.CTkLabel(menu, text=espaciar(traducir("nav_seccion_sistema")), font=fuente(10, True),
                     text_color=color("seccion"), anchor="w").pack(anchor="w", padx=10, pady=(16, 4))

        self._item_nav(menu, "configuracion", "⚙️  Configuración")
        self._item_nav(menu, "acerca", "ℹ️  Acerca de")

        # Pie inferior: línea divisoria + versión
        pie = ctk.CTkFrame(self.lat, fg_color="transparent")
        pie.pack(side="bottom", fill="x", padx=14, pady=(0, 14))
        ctk.CTkFrame(pie, height=1, corner_radius=0, fg_color=color("borde")).pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(pie, text=f"{APP_NOMBRE} {APP_VERSION}", font=fuente(11),
                     text_color=color("texto_sub")).pack(side="left", padx=4)

    def _atajo_espacio(self, _evento=None):
        """Barra espaciadora = pausar/reanudar la detección (solo en Abecedario y Palabras)."""
        try:
            if isinstance(self.focus_get(), (tk.Entry, tk.Text)):
                return None
        except Exception:
            pass
        pantalla = self.pantallas.get(self.actual)
        if pantalla is not None and getattr(pantalla, "permite_pausa", False):
            pantalla.alternar_pausa()
            return "break"
        return None

    def _item_nav(self, padre, clave, texto):
        texto = tr(texto)                      # traduce primero (las claves llevan emoji)
        _, _, resto = texto.partition("  ")    # separa el emoji del texto
        img = icono_color(clave, 16)
        etiqueta = f"  {resto}" if img is not None else f"  {texto}"
        b = ctk.CTkButton(padre, text=etiqueta, image=img, compound="left",
                          anchor="w", height=38,
                          corner_radius=12, font=fuente(13), fg_color="transparent",
                          text_color=color("nav_txt"), hover_color=color("nav_hover"),
                          command=lambda c=clave: self.mostrar(c))
        b.pack(fill="x", pady=2)
        self.botones_nav[clave] = b

    # ---- Navegación y transición sin parpadeos
    def mostrar(self, nombre):
        """Empaca la nueva pantalla antes de desmontar la anterior (sin cuadros negros)."""
        if nombre not in self.pantallas:
            if nombre not in dict(self._clases_pantallas()):
                return
            traducir_arbol(self._crear_pantalla(nombre))  # aún no creada: se crea al vuelo

        anterior = self.pantallas.get(self.actual)
        pantalla = self.pantallas[nombre]

        pantalla.pack(fill="both", expand=True)
        pantalla.lift()

        if anterior and anterior != pantalla:
            anterior.al_ocultar()
            anterior.pack_forget()

        self.actual = nombre
        pantalla.al_mostrar()
        self._marcar_nav(nombre)

    def _marcar_nav(self, activo):
        for clave, b in self.botones_nav.items():
            act = (clave == activo)
            b.configure(
                fg_color=color("primario") if act else "transparent",
                text_color=color("texto_sobre_primario") if act else color("nav_txt"),
                hover_color=color("primario_osc") if act else color("nav_hover"),
                font=fuente(13, act)
            )

    # ---- Cambio de tema
    def cambiar_tema(self, tema):
        _estado_global["tema"] = tema
        ctk.set_appearance_mode("dark" if tema == "dark" else "light")
        self.config(bg=color_actual("fondo"))
        self.after(40, self.refrescar_todo)

    def refrescar_todo(self):
        self.configure(fg_color=color("fondo"))
        self.lat.configure(fg_color=color("lateral"), border_color=color("borde"))
        self.top.configure(fg_color=color("lateral"), border_color=color("borde"))
        self.contenedor.configure(fg_color=color("fondo"))
        self.config(bg=color_actual("fondo"))
        self._marcar_nav(self.actual)

        for p in self.pantallas.values():
            p.refrescar_tema()

    # ---- Cambio de idioma
    def cambiar_idioma(self, idioma):
        _estado_global["idioma"] = idioma
        self.ajustes["idioma"] = idioma
        self.recargar_diseno()

    def recargar_diseno(self):
        """Vuelve a construir menús y pantallas (idioma o colores nuevos)."""
        self.after(60, lambda: self._reconstruir_interfaz(self.actual or "inicio"))


# ============================================================
#                      PUNTO DE ENTRADA
# ============================================================
def _precargar_reconocimiento():
    """Importa senavoz (MediaPipe, etc.) en segundo plano mientras suena la intro."""
    try:
        importlib.import_module(MODULO_RECONOCIMIENTO)
    except Exception:
        pass  # conectar_modulos mostrará el aviso


def main():
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")
    precarga = threading.Thread(target=_precargar_reconocimiento, daemon=True)
    app = App()

    def _conectar():
        if precarga.is_alive():
            app.after(100, _conectar)
        else:
            conectar_modulos(app)  # el módulo ya está en caché: es instantáneo

    def _iniciar_precarga():
        # senavoz se importa DESPUÉS de la intro para no quitarle CPU al vídeo
        intro = getattr(app, "intro", None)
        if intro is not None and not intro.terminada:
            app.after(100, _iniciar_precarga)
            return
        precarga.start()
        _conectar()

    app.after(100, _iniciar_precarga)
    app.mainloop()


if __name__ == "__main__":
    main()