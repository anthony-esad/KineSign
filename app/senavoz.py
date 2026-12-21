import os
import random
import re
import socket
import threading
import time
import unicodedata
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import messagebox
from urllib.parse import urlparse

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # webcam más rápido
import cv2
import mediapipe as mp
import numpy as np

# Detector de palabras LSEC (archivo aparte: detector_palabras.py)
from detector_palabras import DetectorDinamicoLSEC

# YOLO opcional: recupera manos que MediaPipe pierde en movimientos rápidos
try:
    from yolo_manos import DetectorManosHibrido
except Exception:
    DetectorManosHibrido = None

# Detección de manos robusta (archivo aparte: manos_robustas.py): mano de lado,
# horizontal, movimiento rápido, poca luz y manos juntas/cruzadas.
try:
    from manos_robustas import DetectorManosRobusto
except Exception as _error:
    print(f"[manos_robustas] no disponible: {_error!r}")
    DetectorManosRobusto = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # sin Pillow se usa el texto simple de OpenCV
    Image = ImageDraw = ImageFont = None

# La voz vive en voz.py (cola + hilo propio, no bloquea la interfaz).
try:
    from voz import obtener_voz
except ImportError:
    obtener_voz = None


 
#                  CARPETA DE IMÁGENES (ASSETS)
 
CARPETA_PROYECTO = Path(__file__).resolve().parent


def _buscar_carpeta_assets():
    """Acepta assets, ASSETS o Assets (en Linux/Mac importa la mayúscula)."""
    for nombre in ("assets", "ASSETS", "Assets"):
        ruta = CARPETA_PROYECTO / nombre
        if ruta.is_dir():
            return ruta
    return CARPETA_PROYECTO / "assets"


RUTA_ASSETS = _buscar_carpeta_assets()

# Nombres que se buscan dentro de assets para el pajarito del juego.
# Pon tu imagen con cualquiera de estos nombres (de preferencia PNG con fondo transparente).
NOMBRES_IMAGEN_PAJARO = (
    "pajaro.png", "pajarito.png", "bird.png", "ave.png",
    "pajaro.webp", "pajarito.webp", "pajaro.jpg", "pajarito.jpg",
)


 
#     CLASIFICADOR (la lógica de detección vive en clasificador.py)
 
from clasificador import (  # noqa: E402
    CONFIGURACION, LETRAS_ALFABETO, PARES_PUNTA_NUDILLO,
    MUNECA, PULGAR_NUDILLO, PULGAR_ARTICULACION, PULGAR_PUNTA,
    INDICE_NUDILLO, INDICE_ARTICULACION, INDICE_PUNTA,
    MEDIO_NUDILLO, MEDIO_ARTICULACION, MEDIO_PUNTA,
    ANULAR_NUDILLO, ANULAR_ARTICULACION, ANULAR_PUNTA,
    MENIQUE_NUDILLO, MENIQUE_ARTICULACION, MENIQUE_PUNTA,
    ClasificadorLetras, EstabilizadorLetra, letra_original_AF,
)


 
#                          VOZ
 
# Estas funciones son las que usa main.py (Servicios) y los modos de aquí.

def _voz_activada(ajustes):
    """Lee el interruptor 'voz' de Configuración (por defecto: activada)."""
    if ajustes is None:
        return True
    return bool(ajustes.get("voz", True))


def _obtener_voz_segura():
    """Devuelve la voz compartida o None si voz.py / pyttsx3 no funcionan."""
    if obtener_voz is None:
        return None
    try:
        return obtener_voz()
    except Exception as error:
        print(f"[SeñaVoz] No se pudo iniciar la voz: {error}")
        return None


def hablar(texto, idioma="es"):
    """Dice un texto en segundo plano (no bloquea)."""
    voz = _obtener_voz_segura()
    if voz is not None:
        voz.hablar(texto, idioma=idioma)


def hablar_letra(letra, idioma="es"):
    """Dice el nombre de una letra; si hay otra letra pendiente, la reemplaza."""
    voz = _obtener_voz_segura()
    if voz is not None:
        voz.hablar_letra(letra, reemplazar=True, idioma=idioma)


def detener_voz():
    """Corta lo que se esté diciendo y vacía la cola."""
    if obtener_voz is None:
        return
    try:
        obtener_voz().detener()
    except Exception:
        pass


def cerrar_voz():
    """Cierra el hilo de voz (se llama al cerrar la aplicación)."""
    try:
        from voz import cerrar_voz as cerrar_voz_compartida
        cerrar_voz_compartida()
    except Exception:
        pass


 
#                    UTILIDADES COMUNES
 

def _fuente_camara():
    """Fuente de video: 0 (webcam), otro número, o una URL (celular por IP).
    Se lee de camara.txt (junto al programa) o de la variable SENAVOZ_CAMARA."""
    texto = os.environ.get("SENAVOZ_CAMARA", "").strip()
    archivo = CARPETA_PROYECTO / "camara.txt"
    if not texto and archivo.exists():
        lineas = [l.strip() for l in archivo.read_text(encoding="utf-8").splitlines()
                  if l.strip() and not l.strip().startswith("#")]
        texto = lineas[0] if lineas else ""
    if not texto:
        return 0
    return int(texto) if texto.isdigit() else texto


def _celular_conectado(url, espera=0.8):
    """True si el celular responde en la red (la app de cámara IP está abierta)."""
    try:
        p = urlparse(url)
        puertos = {"http": 80, "https": 443, "rtsp": 554}
        puerto = p.port or puertos.get(p.scheme, 80)
        if not p.hostname:
            return False
        with socket.create_connection((p.hostname, puerto), timeout=espera):
            return True
    except (OSError, ValueError):
        return False


def _fuente_automatica():
    """Cámara de la PC por defecto (0). Solo si hay un celular IP configurado
    (camara.txt o SENAVOZ_CAMARA) Y está conectado, se usa el celular."""
    fuente = _fuente_camara()
    if isinstance(fuente, str) and _celular_conectado(fuente):
        return fuente
    return fuente if isinstance(fuente, int) else 0


class CamaraRemota:
    """Cámara por URL (celular) sin retraso: un hilo lee todo el tiempo y
    read() entrega siempre el ÚLTIMO fotograma, descartando los viejos."""

    def __init__(self, fuente):
        self._cap = cv2.VideoCapture(fuente, cv2.CAP_FFMPEG)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._nuevo = False
        self._activo = self._cap.isOpened()
        if self._activo:
            threading.Thread(target=self._leer, daemon=True).start()

    def _leer(self):
        fallos = 0
        while self._activo:
            ok, frame = self._cap.read()
            if not ok:
                fallos += 1
                if fallos > 50:          # transmisión perdida
                    break
                time.sleep(0.02)
                continue
            fallos = 0
            with self._lock:
                self._frame, self._nuevo = frame, True
        self._activo = False

    def isOpened(self):
        return self._activo

    def read(self):
        for _ in range(100):             # espera hasta 1 s un fotograma nuevo
            with self._lock:
                if self._nuevo:
                    self._nuevo = False
                    return True, self._frame
            if not self._activo:
                break
            time.sleep(0.01)
        return False, None

    def set(self, *args):
        return False                     # la resolución se fija en la app del celular

    def release(self):
        self._activo = False
        time.sleep(0.05)
        self._cap.release()


def _abrir_webcam(indice):
    """Cámara de la PC. En Windows, DirectShow abre en ~1 s (el backend por defecto tarda mucho)."""
    if os.name == "nt":
        cam = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
        if cam.isOpened():
            cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            return cam
        cam.release()
    return cv2.VideoCapture(indice)


def abrir_camara(fuente=None, avisar=True):
    """fuente: 0, 1... = cámara de la PC; "http://..." = celular por IP.
    Con None o "auto": cámara de la PC, y el celular IP solo si está conectado."""
    if fuente is None or fuente == "auto":
        fuente = _fuente_automatica()
    es_url = isinstance(fuente, str)
    if es_url:
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")
        camara = CamaraRemota(fuente)
        if not camara.isOpened():
            print(f"[camara] no se pudo abrir {fuente}; se usa la cámara de la PC")
            camara = _abrir_webcam(0)
            es_url = False
    else:
        camara = _abrir_webcam(int(fuente))
    if not camara.isOpened():
        if avisar:
            messagebox.showerror("SeñaVoz", "No se pudo abrir la cámara")
        return None
    if not es_url:                       # la resolución del celular se fija en su app
        camara.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        camara.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        try:
            camara.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    return camara


def crear_detector_manos(**config):
    """Detector de manos de todo el programa: manos_robustas.py; si falta, MediaPipe normal."""
    ajustes = dict(model_complexity=1, min_detection_confidence=0.75,
                   min_tracking_confidence=0.75, max_num_hands=1)
    ajustes.update(config)
    ajustes["min_detection_confidence"] = max(0.75, float(ajustes.get("min_detection_confidence", 0.75)))
    ajustes["min_tracking_confidence"] = max(0.75, float(ajustes.get("min_tracking_confidence", 0.75)))
    if DetectorManosRobusto is not None:
        try:
            return DetectorManosRobusto(**ajustes)
        except Exception as error:
            print(f"[manos_robustas] se usa MediaPipe normal: {error!r}")
    if DetectorManosHibrido is not None and ajustes.get("max_num_hands", 1) > 1:
        return DetectorManosHibrido(**ajustes)
    return mp.solutions.hands.Hands(**ajustes)


def poner_letra(imagen, letra, posicion, escala, color, grosor):
    """Letra grande con sombra suave. Con fuente real dibuja la Ñ completa;
    sin ella usa el truco de la N con tilde."""
    tam = int(escala * 30)
    if obtener_fuente(tam) is not None:
        poner_texto(imagen, letra, posicion[0], posicion[1], tam, color, ancla="ls")
        return
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    letra_base = "N" if letra == "Ñ" else letra
    desplazamiento = max(2, int(escala * 1.5))
    for color_capa, mover, extra in (((15, 15, 15), desplazamiento, 3), (color, 0, 0)):
        x, y = posicion[0] + mover, posicion[1] + mover
        cv2.putText(imagen, letra_base, (x, y), fuente, escala, color_capa, grosor + extra, cv2.LINE_AA)
        if letra == "Ñ":
            (_, alto_texto), _ = cv2.getTextSize(letra_base, fuente, escala, grosor)
            cv2.putText(imagen, "~", (x, int(y - alto_texto * 0.8)), fuente, escala,
                        color_capa, grosor + extra, cv2.LINE_AA)


def _centrar_ventana(ventana, ancho, alto):
    ventana.update_idletasks()
    x = (ventana.winfo_screenwidth() // 2) - ancho // 2
    y = (ventana.winfo_screenheight() // 2) - alto // 2
    ventana.geometry(f"+{x}+{y}")


def dialogo_final(titulo, mensaje, botones, color="#00b4d8"):
    """Ventana final (soporta emojis). botones = [(texto, valor), ...]. Cerrar = último botón."""
    ventana = tk.Tk()
    ventana.title("SeñaVoz")
    ventana.geometry("520x330")
    ventana.configure(bg="#1e1e24")
    ventana.resizable(False, False)
    _centrar_ventana(ventana, 520, 330)
    ventana.attributes("-topmost", True)
    resultado = [botones[-1][1]]

    tk.Label(ventana, text=titulo, font=("Arial", 24, "bold"), fg=color, bg="#1e1e24").pack(pady=(25, 8))
    tk.Label(ventana, text=mensaje, font=("Arial", 14), fg="white", bg="#1e1e24",
             justify="center").pack(pady=(0, 15))

    def elegir(valor):
        resultado[0] = valor
        ventana.destroy()

    colores_botones = ["#0077b6", "#2a9d8f", "#e76f51"]
    for posicion, (texto, valor) in enumerate(botones):
        tk.Button(ventana, text=texto, font=("Arial", 13, "bold"), bg=colores_botones[posicion % 3],
                  fg="white", width=22, relief="flat", cursor="hand2",
                  command=lambda valor_boton=valor: elegir(valor_boton)).pack(pady=5)

    ventana.protocol("WM_DELETE_WINDOW", ventana.destroy)
    ventana.mainloop()
    return resultado[0]


 
#                 ESTILO VISUAL MODERNO (HUD)
 
# Paleta en BGR (el orden de OpenCV).
COLOR_PANEL = (34, 28, 26)
COLOR_BORDE = (92, 82, 74)
COLOR_TEXTO = (250, 250, 250)
COLOR_TEXTO_SUAVE = (190, 175, 160)
COLOR_ACENTO = (191, 212, 45)     # turquesa
COLOR_VERDE = (94, 197, 34)
COLOR_ROJO = (68, 68, 239)
COLOR_GRIS = (120, 110, 102)

# Fuentes que se buscan (negrita). Si pones "fuente.ttf" en assets, se usa esa.
NOMBRES_FUENTE = ("fuente.ttf", "font.ttf", "segoeuisb.ttf", "segoeuib.ttf", "arialbd.ttf",
                  "calibrib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
                  "Arial Bold.ttf", "Helvetica.ttc")
_ESTADO_FUENTE = {"nombre": None, "buscada": False}
_CACHE_FUENTES = {}
_CACHE_PARCHES = {}


def _buscar_nombre_fuente():
    if _ESTADO_FUENTE["buscada"]:
        return _ESTADO_FUENTE["nombre"]
    _ESTADO_FUENTE["buscada"] = True
    if ImageFont is None:
        return None
    for nombre in NOMBRES_FUENTE:
        ruta = str(RUTA_ASSETS / nombre) if nombre in ("fuente.ttf", "font.ttf") else nombre
        try:
            ImageFont.truetype(ruta, 20)
            _ESTADO_FUENTE["nombre"] = ruta
            break
        except Exception:
            continue
    return _ESTADO_FUENTE["nombre"]


def obtener_fuente(tam):
    """Fuente TrueType (Pillow) del tamaño pedido, o None si no hay ninguna."""
    nombre = _buscar_nombre_fuente()
    if nombre is None:
        return None
    tam = max(8, int(tam))
    if tam not in _CACHE_FUENTES:
        _CACHE_FUENTES[tam] = ImageFont.truetype(nombre, tam)
    return _CACHE_FUENTES[tam]


def _sin_tildes(texto):
    texto = texto.translate({ord("·"): "-", ord("—"): "-", ord("–"): "-"})
    return "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))


def _parche_texto(texto, tam, color, ancla, sombra):
    """Pre-dibuja el texto (con sombra suave) en un parche BGRA; se guarda en caché."""
    clave = (texto, tam, color, ancla, sombra)
    if clave in _CACHE_PARCHES:
        return _CACHE_PARCHES[clave]
    fuente = obtener_fuente(tam)
    if fuente is None:
        return None
    try:
        margen = (tam // 4 + 4) if sombra else 2
        izq, arr, der, aba = fuente.getbbox(texto, anchor=ancla)
        ancho_p, alto_p = der - izq + 2 * margen, aba - arr + 2 * margen
        capa = Image.new("L", (ancho_p, alto_p), 0)
        ImageDraw.Draw(capa).text((margen - izq, margen - arr), texto, font=fuente, fill=255, anchor=ancla)
        alfa_texto = np.asarray(capa, dtype=np.float32) / 255.0
        if sombra:
            mover = max(2, tam // 14)
            desplazada = np.zeros_like(alfa_texto)
            desplazada[mover:, mover:] = alfa_texto[:-mover, :-mover]
            alfa_sombra = np.clip(cv2.GaussianBlur(desplazada, (0, 0), max(1.5, tam / 18.0)) * 1.5, 0.0, 0.9)
        else:
            alfa_sombra = np.zeros_like(alfa_texto)
        alfa_total = alfa_texto + alfa_sombra * (1.0 - alfa_texto)
        color_bgr = np.array(color, dtype=np.float32).reshape(1, 1, 3)
        bgr = color_bgr * alfa_texto[..., None] / np.maximum(alfa_total[..., None], 1e-4)
        parche = np.dstack([np.clip(bgr, 0, 255), alfa_total * 255.0]).astype(np.uint8)
        resultado = (parche, izq - margen, arr - margen, der - izq)
    except Exception:
        return None
    if len(_CACHE_PARCHES) > 400:
        _CACHE_PARCHES.clear()
    _CACHE_PARCHES[clave] = resultado
    return resultado


def _texto_cv2(imagen, texto, x, y, tam, color, ancla, sombra):
    """Respaldo sin Pillow/fuentes: texto de OpenCV (sin tildes)."""
    texto = _sin_tildes(texto)
    escala = tam / 32.0
    grosor = max(1, int(round(escala * 1.6)))
    (ancho_t, alto_t), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    px = x if ancla[0] == "l" else (x - ancho_t // 2 if ancla[0] == "m" else x - ancho_t)
    py = {"t": y + alto_t, "m": y + alto_t // 2, "s": y}.get(ancla[1], y + alto_t)
    if sombra:
        cv2.putText(imagen, texto, (px + 2, py + 2), cv2.FONT_HERSHEY_SIMPLEX, escala,
                    (0, 0, 0), grosor + 2, cv2.LINE_AA)
    cv2.putText(imagen, texto, (px, py), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)
    return ancho_t


def poner_texto(imagen, texto, x, y, tam, color=COLOR_TEXTO, ancla="lt", sombra=True):
    """Texto moderno con sombra suave, tildes y ñ. Devuelve el ancho dibujado (px).
    ancla = 2 letras: horizontal (l izquierda, m centro, r derecha) +
    vertical (t arriba, m centro, s línea base)."""
    texto = str(texto)
    if not texto:
        return 0
    x, y, tam = int(x), int(y), max(8, int(tam))
    color = tuple(int(c) for c in color)
    datos = _parche_texto(texto, tam, color, ancla, sombra)
    if datos is None:
        return _texto_cv2(imagen, texto, x, y, tam, color, ancla, sombra)
    parche, mover_x, mover_y, ancho_texto = datos
    alto_p, ancho_p = parche.shape[:2]
    dibujar_imagen_transparente(imagen, parche, x + mover_x + ancho_p // 2, y + mover_y + alto_p // 2)
    return ancho_texto


def medir_texto(texto, tam):
    fuente = obtener_fuente(tam)
    if fuente is not None:
        return int(fuente.getlength(str(texto)))
    return int(len(str(texto)) * tam * 0.6)


def ajustar_tam(texto, tam, ancho_max):
    """Reduce el tamaño hasta que el texto quepa en ancho_max."""
    tam = int(tam)
    while tam > 12 and medir_texto(texto, tam) > ancho_max:
        tam -= 1
    return tam


def _mascara_redondeada(ancho, alto, radio):
    radio = int(max(0, min(radio, ancho // 2, alto // 2)))
    mascara = np.zeros((alto, ancho), np.uint8)
    cv2.rectangle(mascara, (radio, 0), (ancho - 1 - radio, alto - 1), 255, -1)
    cv2.rectangle(mascara, (0, radio), (ancho - 1, alto - 1 - radio), 255, -1)
    for cx, cy in ((radio, radio), (ancho - 1 - radio, radio),
                   (radio, alto - 1 - radio), (ancho - 1 - radio, alto - 1 - radio)):
        cv2.circle(mascara, (cx, cy), radio, 255, -1, cv2.LINE_AA)
    return mascara


def panel_redondeado(imagen, x0, y0, x1, y1, color=COLOR_PANEL, alfa=0.6, radio=18, borde=None, grosor_borde=2):
    """Panel con esquinas redondeadas, translúcido y con borde opcional."""
    alto, ancho = imagen.shape[:2]
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x1, ancho), min(y1, alto)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    mascara = _mascara_redondeada(x1 - x0, y1 - y0, radio)[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    zona = imagen[ay0:ay1, ax0:ax1]
    if alfa > 0 and color is not None:
        a = (mascara[..., None].astype(np.float32) / 255.0) * alfa
        zona[:] = (zona * (1.0 - a) + np.array(color, np.float32) * a).astype(np.uint8)
    if borde is not None:
        interior = cv2.erode(mascara, np.ones((3, 3), np.uint8), iterations=grosor_borde)
        linea = cv2.subtract(mascara, interior)
        b = (linea[..., None].astype(np.float32) / 255.0) * 0.95
        zona[:] = (zona * (1.0 - b) + np.array(borde, np.float32) * b).astype(np.uint8)


def barra_progreso(imagen, x, y, ancho_barra, alto_barra, fraccion, color=COLOR_ACENTO):
    panel_redondeado(imagen, x, y, x + ancho_barra, y + alto_barra, COLOR_GRIS, 0.55, alto_barra // 2)
    fraccion = max(0.0, min(1.0, fraccion))
    if fraccion > 0:
        relleno = max(alto_barra, int(ancho_barra * fraccion))
        panel_redondeado(imagen, x, y, x + relleno, y + alto_barra, color, 1.0, alto_barra // 2)


def dibujar_corazon(imagen, cx, cy, radio, color):
    for dx in (-0.5, 0.5):
        cv2.circle(imagen, (int(cx + dx * radio), int(cy - 0.2 * radio)), int(radio * 0.58), color, -1, cv2.LINE_AA)
    puntos = np.array([(cx - 1.07 * radio, cy - 0.02 * radio), (cx + 1.07 * radio, cy - 0.02 * radio),
                       (cx, cy + 1.15 * radio)], np.int32)
    cv2.fillConvexPoly(imagen, puntos, color, cv2.LINE_AA)


def dibujar_mano(imagen, puntos):
    """Esqueleto de la mano con el estilo de la app (puntos turquesa, líneas claras)."""
    DIBUJO.draw_landmarks(
        imagen, puntos, MANOS.HAND_CONNECTIONS,
        DIBUJO.DrawingSpec(color=COLOR_ACENTO, thickness=-1, circle_radius=4),
        DIBUJO.DrawingSpec(color=(245, 245, 245), thickness=2))


def _indicador(imagen, texto, color, x_derecha, y_centro, esc):
    """Punto de color + texto, alineado a la derecha. Devuelve la nueva X libre."""
    ancho_texto = poner_texto(imagen, texto, x_derecha, y_centro, int(16 * esc), COLOR_TEXTO, "rm")
    cv2.circle(imagen, (x_derecha - ancho_texto - int(16 * esc), y_centro), int(6 * esc), color, -1, cv2.LINE_AA)
    return x_derecha - ancho_texto - int(44 * esc)


def barra_titulo(imagen, titulo, voz=None):
    """Barra flotante superior. voz = True/False (o None para ocultarla),
    estado = (texto, color). Devuelve la Y donde termina la barra."""
    alto, ancho = imagen.shape[:2]
    esc = ancho / 1280.0
    margen, y0, alto_barra = int(20 * esc), int(14 * esc), int(56 * esc)
    y_centro = y0 + alto_barra // 2
    panel_redondeado(imagen, margen, y0, ancho - margen, y0 + alto_barra, COLOR_PANEL, 0.62,
                     int(20 * esc), COLOR_BORDE)
    cv2.circle(imagen, (margen + int(26 * esc), y_centro), int(7 * esc), COLOR_ACENTO, -1, cv2.LINE_AA)
    poner_texto(imagen, titulo, margen + int(46 * esc), y_centro, int(24 * esc), COLOR_TEXTO, "lm")
    x_der = ancho - margen - int(22 * esc)
    if voz is not None:
        x_der = _indicador(imagen, "VOZ ON" if voz else "VOZ OFF", COLOR_VERDE if voz else COLOR_GRIS,
                           x_der, y_centro, esc)
    return y0 + alto_barra


def hud_flappy(imagen, nivel, total_niveles, puntos, pasados, meta, vidas, vidas_max):
    """Barra superior de Flappy: nivel, puntos, meta con barra de progreso y vidas."""
    alto, ancho = imagen.shape[:2]
    esc = ancho / 1280.0
    x0, y0, x1 = int(20 * esc), int(14 * esc), ancho - int(20 * esc)
    alto_barra = int(72 * esc)
    panel_redondeado(imagen, x0, y0, x1, y0 + alto_barra, COLOR_PANEL, 0.62, int(22 * esc), COLOR_BORDE)
    poner_texto(imagen, "Flappy Señas", x0 + int(26 * esc), y0 + alto_barra // 2, int(26 * esc), COLOR_ACENTO, "lm")

    def dato(titulo, valor, fraccion_x):
        x = int(ancho * fraccion_x)
        poner_texto(imagen, titulo, x, y0 + int(12 * esc), max(11, int(12 * esc)), COLOR_TEXTO_SUAVE, "lt")
        return x, poner_texto(imagen, valor, x, y0 + int(30 * esc), int(28 * esc), COLOR_TEXTO, "lt")

    dato("NIVEL", f"{nivel}/{total_niveles}", 0.30)
    dato("PUNTOS", str(puntos), 0.43)
    x_meta, ancho_meta = dato("META", f"{pasados}/{meta}", 0.56)
    barra_progreso(imagen, x_meta + ancho_meta + int(14 * esc), y0 + int(40 * esc), int(110 * esc),
                   int(10 * esc), pasados / max(meta, 1), COLOR_ACENTO)
    for n in range(vidas_max):
        color = COLOR_ROJO if n < vidas else COLOR_GRIS
        dibujar_corazon(imagen, x1 - int(36 * esc) - n * int(40 * esc), y0 + alto_barra // 2, int(14 * esc), color)


 
#                    MENÚS (versión sin interfaz SIGNA)
 

def _ventana_menu(subtitulo, opciones):
    """Menú con el mismo estilo del original. opciones = [(texto, valor, color)]. Devuelve valor o None."""
    ventana = tk.Tk()
    ventana.title("SeñaVoz")
    ventana.geometry("500x450")
    ventana.configure(bg="#1e1e24")
    ventana.resizable(False, False)
    _centrar_ventana(ventana, 500, 450)

    tk.Label(ventana, text="SEÑAVOZ", font=("Arial", 32, "bold"),
             fg="#00b4d8", bg="#1e1e24").pack(pady=30)
    tk.Label(ventana, text=subtitulo, font=("Arial", 14),
             fg="#aaaaaa", bg="#1e1e24").pack(pady=5)

    opcion_elegida = [None]

    def elegir(valor):
        opcion_elegida[0] = valor
        ventana.destroy()

    for texto, valor, color in opciones:
        tk.Button(ventana, text=texto, font=("Arial", 16, "bold"),
                  bg=color, fg="white", width=20, height=2,
                  relief="flat", cursor="hand2",
                  command=lambda valor_boton=valor: elegir(valor_boton)).pack(pady=12)

    ventana.mainloop()
    return opcion_elegida[0]


def mostrar_menu():
    return _ventana_menu("Elige un modo", [
        ("ABECEDARIO", "abecedario", "#0077b6"),
        ("PALABRAS", "palabras", "#2a9d8f"),
        ("JUEGOS", "juegos", "#e76f51"),
    ])


def menu_juegos():
    return _ventana_menu("Elige un juego", [
        ("🐦 Flappy Señas", "flappy", "#0077b6"),
        ("🔤 Forma la Palabra", "palabra", "#2a9d8f"),
        ("← Volver", "volver", "#6c757d"),
    ])


 
#                    MODO ABECEDARIO
 

def modo_abecedario(ajustes=None):
    def dibujar_caja_mano(imagen, puntos_mano):
        alto, ancho, _ = imagen.shape
        x_min, y_min = ancho, alto
        x_max, y_max = 0, 0
        for punto in puntos_mano.landmark:
            x, y = int(punto.x * ancho), int(punto.y * alto)
            x_min = min(x_min, x)
            y_min = min(y_min, y)
            x_max = max(x_max, x)
            y_max = max(y_max, y)
        cv2.rectangle(imagen, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

    dibujo_mp = mp.solutions.drawing_utils
    estilos_mp = mp.solutions.drawing_styles
    manos_mp = mp.solutions.hands

    camara = abrir_camara()
    if camara is None:
        return

    clasificador = ClasificadorLetras()
    estabilizador = EstabilizadorLetra(7, 5)
    mostrar_depuracion = False

    # ---- Voz: dice cada letra nueva una sola vez (no la repite mientras la mantienes)
    voz_activada = _voz_activada(ajustes)
    ultima_letra_hablada = ""
    momento_ultima_voz = 0.0
    fotogramas_sin_letra = 0

    with crear_detector_manos(max_num_hands=1) as detector:

        while camara.isOpened():
            lectura_correcta, imagen = camara.read()
            if not lectura_correcta:
                continue

            imagen = cv2.flip(imagen, 1)
            imagen.flags.writeable = False
            imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
            resultados = detector.process(imagen)
            imagen.flags.writeable = True
            imagen = cv2.cvtColor(imagen, cv2.COLOR_RGB2BGR)

            alto, ancho, _ = imagen.shape
            letra = ""

            if resultados.multi_hand_landmarks:
                for puntos_mano in resultados.multi_hand_landmarks:
                    dibujo_mp.draw_landmarks(
                        imagen, puntos_mano, manos_mp.HAND_CONNECTIONS,
                        estilos_mp.get_default_hand_landmarks_style(),
                        estilos_mp.get_default_hand_connections_style())

                    dibujar_caja_mano(imagen, puntos_mano)
                    letra = estabilizador.actualizar(clasificador.detectar(puntos_mano, ancho, alto))
            else:
                clasificador.reiniciar()
                estabilizador.actualizar("")

            if letra:
                poner_letra(imagen, letra, (50, 170), 5.0, (0, 0, 255), 8)

            # ---- Hablar la letra detectada
            ahora = time.time()
            if letra:
                fotogramas_sin_letra = 0
                if voz_activada and letra != ultima_letra_hablada \
                   and ahora - momento_ultima_voz > 0.5:
                    hablar_letra(letra)
                    ultima_letra_hablada = letra
                    momento_ultima_voz = ahora
            else:
                fotogramas_sin_letra += 1
                if fotogramas_sin_letra > 15:
                    ultima_letra_hablada = ""  # permite repetir la misma letra después

            if mostrar_depuracion and clasificador.datos_depuracion:
                y_texto = 230
                for nombre_dato, valor_dato in clasificador.datos_depuracion.items():
                    cv2.putText(imagen, f"{nombre_dato}: {valor_dato}", (20, y_texto),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    y_texto += 28

            # Título y estado de la voz
            cv2.putText(imagen, "ABECEDARIO  |  D = Debug  |  V = Voz  |  ESC = Volver", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            texto_voz = "Voz: ON" if voz_activada else "Voz: OFF"
            color_voz = (0, 200, 100) if voz_activada else (100, 100, 110)
            cv2.putText(imagen, texto_voz, (ancho - 140, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_voz, 2)

            cv2.imshow("SeñaVoz - Abecedario", imagen)
            tecla = cv2.waitKey(5) & 0xFF
            if tecla == 27:
                break
            elif tecla in (ord('d'), ord('D')):
                mostrar_depuracion = not mostrar_depuracion
            elif tecla in (ord('v'), ord('V')):
                voz_activada = not voz_activada
                if not voz_activada:
                    detener_voz()

    detener_voz()
    camara.release()
    cv2.destroyAllWindows()


 
#                    MODO PALABRAS
 

 
#       SISTEMA DINÁMICO DE PALABRAS LSEC (CONADIS)
 

def modo_palabras(ajustes=None):
    manos_mp = mp.solutions.hands
    dibujo_mp = mp.solutions.drawing_utils
    estilos_mp = mp.solutions.drawing_styles

    camara = abrir_camara()
    if camara is None:
        return

    config_detector = dict(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.60,
        min_tracking_confidence=0.50
    )
    detector = crear_detector_manos(**config_detector)

    reconocedor = DetectorDinamicoLSEC()
    voz_activada = _voz_activada(ajustes)
    historial = deque(maxlen=8)

    while True:
        lectura_correcta, fotograma = camara.read()
        if not lectura_correcta:
            break

        fotograma = cv2.flip(fotograma, 1)
        alto, ancho, _ = fotograma.shape
        imagen_rgb = cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB)
        resultados = detector.process(imagen_rgb)

        lateralidades = []
        if resultados.multi_handedness:
            for h in resultados.multi_handedness:
                lateralidades.append(h.classification[0].label)

        if resultados.multi_hand_landmarks:
            for puntos_mano in resultados.multi_hand_landmarks:
                dibujo_mp.draw_landmarks(
                    fotograma, puntos_mano, manos_mp.HAND_CONNECTIONS,
                    estilos_mp.get_default_hand_landmarks_style(),
                    estilos_mp.get_default_hand_connections_style())

        reconocedor.aspecto = ancho / alto
        disparo_nom, disparo_txt, disparo_conf, nom_mostrado, txt_mostrado, conf_mostrada, guia = reconocedor.procesar(
            resultados.multi_hand_landmarks, lateralidades)

        # Disparo de voz y registro en historial: SOLO UNA VEZ POR ACCIÓN COMPLETADA
        if disparo_txt:
            historial.appendleft(f"{time.strftime('%H:%M:%S')}  {disparo_txt}")
            if voz_activada:
                hablar(disparo_txt)

        # Interfaz gráfica (HUD)
        cv2.rectangle(fotograma, (0, 0), (ancho, 115), (25, 25, 30), -1)
        cv2.putText(fotograma, "PALABRAS (LSEC - CONADIS)", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 180, 216), 2)

        texto_voz = "Voz: ON" if voz_activada else "Voz: OFF"
        color_voz = (0, 200, 100) if voz_activada else (100, 100, 110)
        cv2.putText(fotograma, texto_voz, (ancho - 140, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_voz, 2)

        if nom_mostrado:
            cv2.putText(fotograma, f"Seña detectada: {nom_mostrado}", (15, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 230, 120), 2)
            cv2.putText(fotograma, f"Confianza: {int(conf_mostrada * 100)}%", (15, 103),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        else:
            cv2.putText(fotograma, guia, (15, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 190), 2)

        # Historial de palabras
        cv2.rectangle(fotograma, (0, alto - 145), (ancho, alto), (25, 25, 30), -1)
        cv2.putText(fotograma, "Historial de señas:", (15, alto - 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 170), 1)
        for pos, linea in enumerate(list(historial)[:5]):
            cv2.putText(fotograma, linea, (15, alto - 90 + pos * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

        cv2.putText(fotograma, "V = Voz  |  C = Limpiar  |  ESC = Volver al menú",
                    (15, alto - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 130, 140), 1)

        cv2.imshow("SeñaVoz - Palabras", fotograma)

        tecla = cv2.waitKey(5) & 0xFF
        if tecla == 27:
            break
        elif tecla in (ord('v'), ord('V')):
            voz_activada = not voz_activada
            if not voz_activada:
                detener_voz()
        elif tecla in (ord('c'), ord('C')):
            historial.clear()

    detener_voz()
    camara.release()
    detector.close()
    cv2.destroyAllWindows()


 
#                    JUEGO: FLAPPY SEÑAS
 

NIVELES_FLAPPY = [
    # velocidad: px por fotograma a 1280 de ancho | hueco: fracción del alto
    # separacion: distancia entre tubos (fracción del ancho) | meta: tubos a pasar
    {"velocidad": 10, "hueco": 0.39, "separacion": 0.50, "meta": 4},
    {"velocidad": 11, "hueco": 0.38, "separacion": 0.46, "meta": 5},
    {"velocidad": 12, "hueco": 0.33, "separacion": 0.42, "meta": 6},
    {"velocidad": 13, "hueco": 0.29, "separacion": 0.40, "meta": 7},
    {"velocidad": 15, "hueco": 0.26, "separacion": 0.38, "meta": 8},
]
VIDAS_FLAPPY = 3

# Tamaño con el que se dibuja el pajarito respecto al círculo de colisión
FACTOR_TAMANO_PAJARO = 1.15


def _decodificar_imagen(ruta):
    """Lee una imagen conservando la transparencia. Funciona con tildes/ñ en la ruta (Windows)."""
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
        imagen = cv2.imdecode(datos, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    if imagen is None:
        return None
    if imagen.ndim == 2:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGRA)
    elif imagen.shape[2] == 3:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2BGRA)
    return imagen


def cargar_imagen_pajaro():
    """Busca la imagen del pajarito en la carpeta assets. Devuelve BGRA o None."""
    rutas = [RUTA_ASSETS / nombre for nombre in NOMBRES_IMAGEN_PAJARO]
    if RUTA_ASSETS.is_dir():
        # Respaldo: cualquier imagen cuyo nombre empiece con "paj" o "bird"
        for patron in ("paj*", "bird*", "ave*"):
            rutas.extend(sorted(RUTA_ASSETS.glob(patron)))

    for ruta in rutas:
        if ruta.is_file():
            imagen = _decodificar_imagen(ruta)
            if imagen is not None:
                print(f"[SeñaVoz] Pajarito cargado desde {ruta}")
                return imagen

    print(f"[SeñaVoz] No se encontró la imagen del pajarito en {RUTA_ASSETS} "
          f"(prueba con 'pajaro.png'). Se usará el círculo amarillo.")
    return None


def escalar_imagen_pajaro(imagen_pajaro, alto_deseado):
    """Redimensiona el pajarito a un alto dado conservando su proporción."""
    alto_original, ancho_original = imagen_pajaro.shape[:2]
    alto_nuevo = max(1, int(alto_deseado))
    ancho_nuevo = max(1, int(ancho_original * alto_nuevo / alto_original))
    return cv2.resize(imagen_pajaro, (ancho_nuevo, alto_nuevo), interpolation=cv2.INTER_AREA)


def dibujar_imagen_transparente(fondo, imagen_bgra, centro_x, centro_y):
    """Pega una imagen con transparencia (alfa) centrada en (centro_x, centro_y).
    Si se sale de la pantalla, se recorta sin dar error."""
    alto_imagen, ancho_imagen = imagen_bgra.shape[:2]
    alto_fondo, ancho_fondo = fondo.shape[:2]

    x_inicio = centro_x - ancho_imagen // 2
    y_inicio = centro_y - alto_imagen // 2

    # Zona visible dentro del fondo
    visible_x0 = max(x_inicio, 0)
    visible_y0 = max(y_inicio, 0)
    visible_x1 = min(x_inicio + ancho_imagen, ancho_fondo)
    visible_y1 = min(y_inicio + alto_imagen, alto_fondo)
    if visible_x0 >= visible_x1 or visible_y0 >= visible_y1:
        return

    recorte = imagen_bgra[visible_y0 - y_inicio:visible_y1 - y_inicio,
                          visible_x0 - x_inicio:visible_x1 - x_inicio]
    transparencia = recorte[:, :, 3:4].astype(np.float32) / 255.0
    zona_fondo = fondo[visible_y0:visible_y1, visible_x0:visible_x1].astype(np.float32)
    mezcla = recorte[:, :, :3].astype(np.float32) * transparencia + zona_fondo * (1.0 - transparencia)
    fondo[visible_y0:visible_y1, visible_x0:visible_x1] = mezcla.astype(np.uint8)


def _partida_flappy(camara, detector, imagen_pajaro):
    """Una partida completa. Devuelve ('ganaste'|'perdiste'|'salir', puntos)."""
    dibujo_mp = mp.solutions.drawing_utils
    manos_mp = mp.solutions.hands

    indice_nivel = 0
    puntos = 0
    vidas = VIDAS_FLAPPY
    tubos = []
    tubos_generados = 0
    tubos_pasados = 0
    pajaro_y = None
    impulso = 0.0
    pinza_anterior = False
    invulnerable_hasta = 0.0
    pausa_hasta = 0.0
    mensaje = ""
    mano_detectada_alguna_vez = False
    tiempo_anterior = time.time()
    pajaro_escalado = None  # la imagen del pajarito ya redimensionada (se calcula una vez)

    while True:
        lectura_correcta, fotograma = camara.read()
        if not lectura_correcta:
            continue
        fotograma = cv2.flip(fotograma, 1)
        alto, ancho, _ = fotograma.shape
        resultados = detector.process(cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB))
        fotograma = (fotograma * 0.55).astype(np.uint8)

        ahora = time.time()
        delta_tiempo = min(ahora - tiempo_anterior, 0.05)
        tiempo_anterior = ahora
        factor_velocidad = delta_tiempo * 60 * (ancho / 1280.0)

        datos_nivel = NIVELES_FLAPPY[indice_nivel]
        radio_pajaro = int(alto * 0.035)
        ancho_tubo = int(ancho * 0.07)
        pajaro_x = int(ancho * 0.25)
        alto_hueco = int(alto * datos_nivel["hueco"])
        if pajaro_y is None:
            pajaro_y = alto / 2

        if imagen_pajaro is not None and pajaro_escalado is None:
            pajaro_escalado = escalar_imagen_pajaro(imagen_pajaro, radio_pajaro * 2 * FACTOR_TAMANO_PAJARO)

        hay_mano = False
        altura_objetivo = pajaro_y
        hay_pinza = False
        if resultados.multi_hand_landmarks:
            puntos_mano = resultados.multi_hand_landmarks[0]
            hay_mano = True
            dibujo_mp.draw_landmarks(fotograma, puntos_mano, manos_mp.HAND_CONNECTIONS)
            punta_indice = np.array([puntos_mano.landmark[INDICE_PUNTA].x * ancho,
                                     puntos_mano.landmark[INDICE_PUNTA].y * alto])
            punta_pulgar = np.array([puntos_mano.landmark[PULGAR_PUNTA].x * ancho,
                                     puntos_mano.landmark[PULGAR_PUNTA].y * alto])
            muneca = np.array([puntos_mano.landmark[MUNECA].x * ancho,
                               puntos_mano.landmark[MUNECA].y * alto])
            nudillo_medio = np.array([puntos_mano.landmark[MEDIO_NUDILLO].x * ancho,
                                      puntos_mano.landmark[MEDIO_NUDILLO].y * alto])
            tamano_mano = max(np.linalg.norm(nudillo_medio - muneca), 1.0)
            altura_objetivo = float(punta_indice[1])
            hay_pinza = np.linalg.norm(punta_indice - punta_pulgar) / tamano_mano < 0.30
            cv2.circle(fotograma, (int(punta_indice[0]), int(punta_indice[1])), 10, (255, 255, 0), 2)

        if hay_mano and not mano_detectada_alguna_vez:
            mano_detectada_alguna_vez = True
            pausa_hasta = ahora + 2.0
            mensaje = f"NIVEL {indice_nivel + 1}"

        en_pausa = ahora < pausa_hasta
        jugando = mano_detectada_alguna_vez and hay_mano and not en_pausa

        if mano_detectada_alguna_vez and hay_mano:
            pajaro_y += (altura_objetivo - pajaro_y) * min(1.0, 0.25 * delta_tiempo * 60)
            if hay_pinza and not pinza_anterior:
                impulso = -18.0 * (alto / 720.0)
            pinza_anterior = hay_pinza
            pajaro_y += impulso * delta_tiempo * 60
            impulso *= 0.85 ** (delta_tiempo * 60)
            pajaro_y = max(radio_pajaro, min(alto - radio_pajaro, pajaro_y))

        if jugando:
            # Generar tubos
            if tubos_generados < datos_nivel["meta"] and \
               (not tubos or tubos[-1]["x"] < ancho - datos_nivel["separacion"] * ancho):
                margen = int(alto * 0.08)
                centro_hueco_y = random.randint(margen + alto_hueco // 2, alto - margen - alto_hueco // 2)
                tubos.append({"x": float(ancho + 10), "centro_hueco_y": centro_hueco_y, "ya_pasado": False})
                tubos_generados += 1

            for tubo in tubos:
                tubo["x"] -= datos_nivel["velocidad"] * factor_velocidad
                if not tubo["ya_pasado"] and tubo["x"] + ancho_tubo < pajaro_x - radio_pajaro:
                    tubo["ya_pasado"] = True
                    tubos_pasados += 1
                    puntos += 10
                # Colisión círculo vs tubos
                if ahora > invulnerable_hasta and pajaro_x + radio_pajaro > tubo["x"] \
                   and pajaro_x - radio_pajaro < tubo["x"] + ancho_tubo:
                    if pajaro_y - radio_pajaro < tubo["centro_hueco_y"] - alto_hueco // 2 \
                       or pajaro_y + radio_pajaro > tubo["centro_hueco_y"] + alto_hueco // 2:
                        vidas -= 1
                        invulnerable_hasta = ahora + 1.5
                        if vidas <= 0:
                            return "perdiste", puntos
            tubos = [tubo for tubo in tubos if tubo["x"] + ancho_tubo > -20]

            if tubos_pasados >= datos_nivel["meta"]:
                puntos += 50
                if indice_nivel == len(NIVELES_FLAPPY) - 1:
                    return "ganaste", puntos
                indice_nivel += 1
                tubos, tubos_generados, tubos_pasados = [], 0, 0
                pausa_hasta = ahora + 1.5
                mensaje = f"NIVEL {indice_nivel + 1}"

        # ---- Dibujo
        for tubo in tubos:
            x_izquierda = int(tubo["x"])
            x_derecha = int(tubo["x"]) + ancho_tubo
            borde_superior = tubo["centro_hueco_y"] - alto_hueco // 2
            borde_inferior = tubo["centro_hueco_y"] + alto_hueco // 2
            cv2.rectangle(fotograma, (x_izquierda, 0), (x_derecha, borde_superior), (50, 190, 60), -1)
            cv2.rectangle(fotograma, (x_izquierda, borde_inferior), (x_derecha, alto), (50, 190, 60), -1)
            cv2.rectangle(fotograma, (x_izquierda - 6, borde_superior - 22), (x_derecha + 6, borde_superior),
                          (40, 150, 45), -1)
            cv2.rectangle(fotograma, (x_izquierda - 6, borde_inferior), (x_derecha + 6, borde_inferior + 22),
                          (40, 150, 45), -1)

        parpadea = ahora < invulnerable_hasta and int(ahora * 10) % 2 == 0
        if not parpadea:
            if pajaro_escalado is not None:
                # Pajarito: imagen de la carpeta assets
                dibujar_imagen_transparente(fotograma, pajaro_escalado, pajaro_x, int(pajaro_y))
            else:
                # Respaldo si no hay imagen: el círculo amarillo de siempre
                cv2.circle(fotograma, (pajaro_x, int(pajaro_y)), radio_pajaro, (0, 220, 255), -1)
                cv2.circle(fotograma, (pajaro_x, int(pajaro_y)), radio_pajaro, (0, 120, 160), 2)
                cv2.circle(fotograma, (pajaro_x + radio_pajaro // 3, int(pajaro_y) - radio_pajaro // 4),
                           radio_pajaro // 4, (255, 255, 255), -1)
                cv2.circle(fotograma, (pajaro_x + radio_pajaro // 2, int(pajaro_y) - radio_pajaro // 4),
                           radio_pajaro // 8, (0, 0, 0), -1)

        # HUD
        cv2.rectangle(fotograma, (0, 0), (ancho, 70), (25, 25, 30), -1)
        cv2.putText(fotograma, "FLAPPY SENAS", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 180, 216), 2)
        cv2.putText(fotograma, f"Nivel {indice_nivel + 1}/{len(NIVELES_FLAPPY)}", (300, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(fotograma, f"Puntos: {puntos}", (520, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 220, 100), 2)
        cv2.putText(fotograma, f"Meta: {tubos_pasados}/{datos_nivel['meta']}", (760, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
        for numero_vida in range(VIDAS_FLAPPY):
            color_vida = (60, 60, 230) if numero_vida < vidas else (80, 80, 80)
            cv2.circle(fotograma, (ancho - 40 - numero_vida * 40, 35), 14, color_vida, -1)
        cv2.putText(fotograma, "Dedo indice = altura | Juntar indice y pulgar = impulso | ESC = salir",
                    (15, alto - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        if not mano_detectada_alguna_vez or (not hay_mano and not en_pausa):
            cv2.putText(fotograma, "Muestra tu mano para jugar", (ancho // 2 - 260, alto // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        elif en_pausa:
            cv2.putText(fotograma, mensaje, (ancho // 2 - 150, alto // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 220, 255), 5)

        cv2.imshow("SeñaVoz - Flappy Señas", fotograma)
        if cv2.waitKey(1) & 0xFF == 27:
            return "salir", puntos


def juego_flappy(ajustes=None):
    camara = abrir_camara()
    if camara is None:
        return
    detector = crear_detector_manos()
    imagen_pajaro = cargar_imagen_pajaro()

    while True:
        resultado, puntos = _partida_flappy(camara, detector, imagen_pajaro)
        if resultado == "salir":
            break
        if resultado == "ganaste":
            opcion = dialogo_final("🎉 ¡GANASTE! 🎉",
                                   f"Completaste todos los niveles.\nPuntos: {puntos}",
                                   [("Volver a jugar", "again"), ("Volver al menú", "menu")],
                                   color="#2a9d8f")
        else:
            opcion = dialogo_final("💥 ¡PERDISTE! 💥",
                                   f"Te quedaste sin vidas.\nPuntos: {puntos}",
                                   [("Volver a jugar", "again"), ("Volver al menú", "menu")],
                                   color="#e76f51")
        if opcion != "again":
            break

    camara.release()
    detector.close()
    cv2.destroyAllWindows()


 
#                    JUEGO: FORMA LA PALABRA
 

PALABRAS_JUEGO = ["CASA", "GATO", "SOPA", "LUPA", "PATO", "FLOR", "LOCA", "ROSA"]


def juego_forma_palabra(ajustes=None):
    camara = abrir_camara()
    if camara is None:
        return
    detector = crear_detector_manos()
    dibujo_mp = mp.solutions.drawing_utils
    manos_mp = mp.solutions.hands
    clasificador = ClasificadorLetras()
    estabilizador = EstabilizadorLetra(10, 8)
    voz_activada = _voz_activada(ajustes)

    def elegir_palabra_nueva(palabra_actual=None):
        opciones = [palabra for palabra in PALABRAS_JUEGO if palabra != palabra_actual]
        return random.choice(opciones)

    palabra = elegir_palabra_nueva()
    posicion = 0                  # cuántas letras de la palabra ya están bien
    momento_acierto = 0.0
    letra_incorrecta = ""
    momento_incorrecta = 0.0

    def dibujar_pantalla(fotograma, letra_actual):
        alto, ancho, _ = fotograma.shape
        cv2.rectangle(fotograma, (0, 0), (ancho, 70), (25, 25, 30), -1)
        cv2.putText(fotograma, "FORMA LA PALABRA", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 180, 216), 2)
        cv2.putText(fotograma, "S = Saltar | ESC = Menu", (ancho - 330, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 160, 170), 1)

        tamano_caja, separacion = 130, 25
        ancho_total = len(palabra) * tamano_caja + (len(palabra) - 1) * separacion
        x_inicial = (ancho - ancho_total) // 2
        y_inicial = alto - 260
        for numero_letra, letra_palabra in enumerate(palabra):
            x = x_inicial + numero_letra * (tamano_caja + separacion)
            if numero_letra < posicion:
                color_fondo, color_borde, color_texto = (60, 170, 60), (90, 230, 90), (255, 255, 255)
            elif numero_letra == posicion:
                color_fondo, color_borde, color_texto = (40, 40, 45), (0, 220, 255), (0, 220, 255)
            else:
                color_fondo, color_borde, color_texto = (40, 40, 45), (110, 110, 115), (150, 150, 155)
            cv2.rectangle(fotograma, (x, y_inicial), (x + tamano_caja, y_inicial + tamano_caja), color_fondo, -1)
            cv2.rectangle(fotograma, (x, y_inicial), (x + tamano_caja, y_inicial + tamano_caja), color_borde, 3)
            poner_letra(fotograma, letra_palabra, (x + 30, y_inicial + 100), 2.6, color_texto, 5)

        cv2.putText(fotograma, f"Palabra: {palabra}", (15, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if posicion < len(palabra):
            cv2.putText(fotograma, f"Haz la letra: {palabra[posicion]}", (15, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
        if letra_actual:
            cv2.putText(fotograma, "Detectado:", (ancho - 260, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            poner_letra(fotograma, letra_actual, (ancho - 100, 125), 2.0, (0, 0, 255), 4)
        if time.time() - momento_incorrecta < 1.2 and letra_incorrecta:
            cv2.putText(fotograma, f"Incorrecta ({letra_incorrecta}) - sigue intentando", (15, y_inicial - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 255), 2)

    while True:
        lectura_correcta, fotograma = camara.read()
        if not lectura_correcta:
            continue
        fotograma = cv2.flip(fotograma, 1)
        alto, ancho, _ = fotograma.shape
        resultados = detector.process(cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB))

        letra_estable = ""
        if resultados.multi_hand_landmarks:
            puntos_mano = resultados.multi_hand_landmarks[0]
            dibujo_mp.draw_landmarks(fotograma, puntos_mano, manos_mp.HAND_CONNECTIONS)
            letra_estable = estabilizador.actualizar(clasificador.detectar(puntos_mano, ancho, alto))
        else:
            clasificador.reiniciar()
            estabilizador.actualizar("")

        ahora = time.time()
        if letra_estable and posicion < len(palabra) and ahora - momento_acierto > 0.8:
            if letra_estable == palabra[posicion]:
                posicion += 1
                momento_acierto = ahora
                estabilizador.limpiar()
            else:
                letra_incorrecta = letra_estable
                momento_incorrecta = ahora

        dibujar_pantalla(fotograma, letra_estable)
        cv2.imshow("SeñaVoz - Forma la Palabra", fotograma)
        tecla = cv2.waitKey(1) & 0xFF

        if posicion >= len(palabra):
            cv2.waitKey(400)  # deja ver la palabra completa en verde
            if voz_activada:
                hablar(palabra.capitalize())
            opcion = dialogo_final("🎉 ¡FELICITACIONES! 🎉",
                                   f"Has formado correctamente la palabra {palabra}.",
                                   [("Siguiente palabra", "next"),
                                    ("Jugar de nuevo", "again"),
                                    ("Volver al menú", "menu")],
                                   color="#2a9d8f")
            detener_voz()
            if opcion == "menu":
                break
            palabra = elegir_palabra_nueva(palabra) if opcion == "next" else palabra
            posicion = 0
            momento_acierto = time.time()
            estabilizador.limpiar()
            clasificador.reiniciar()
            continue

        if tecla == 27:
            break
        elif tecla in (ord('s'), ord('S')):
            palabra = elegir_palabra_nueva(palabra)
            posicion = 0
            estabilizador.limpiar()

    detener_voz()
    camara.release()
    detector.close()
    cv2.destroyAllWindows()


 
#   SESIONES INTEGRADAS (cámara dentro de la ventana de main.py)
 
MANOS = mp.solutions.hands
DIBUJO = mp.solutions.drawing_utils
ESTILOS = mp.solutions.drawing_styles
POSE = mp.solutions.pose
FUENTE = cv2.FONT_HERSHEY_SIMPLEX


# ---- Idioma de los textos dibujados sobre la cámara ----------
TEXTOS_CAMARA = {
    "en": {
        "Abecedario": "Alphabet", "Palabras · LSEC": "Words · LSEC",
        "Forma la palabra": "Build the word",
        "LETRA DETECTADA": "LETTER DETECTED", "SEÑA DETECTADA": "SIGN DETECTED",
        "ESPERANDO SEÑA": "WAITING FOR SIGN", "Confianza": "Confidence",
        "HISTORIAL": "HISTORY", "Aún no hay señas": "No signs yet",
        "PALABRA": "WORD", "DETECTADO": "DETECTED", "Haz la letra": "Sign the letter",
    },
}
PALABRAS_CAMARA = {   # clave: palabra en español, minúscula y sin tildes
    "en": {
        "hola": "hello", "gracias": "thank you", "por favor": "please", "si": "yes",
        "no": "no", "ayuda": "help", "bien": "good", "perdon": "sorry",
        "amigo": "friend", "chao": "bye",
        "¿esta bien?": "is it okay?",
        "¿que horario tiene?": "what are your hours?",
        "¿que va a pagar?": "what are you going to pay?",
        "abrir cuenta": "open an account",
        "¿donde estudio?": "where did you study?",
        "¿quien me puede ayudar?": "who can help me?",
        "banco": "bank",
        "¿como te sientes?": "how do you feel?",
        "¿cuanto dinero necesita?": "how much money do you need?",
        "buenos dias": "good morning",
        "¿en que le puedo ayudar?": "how can i help you?",
        "mucho gusto": "nice to meet you",
        "mi nombre es": "my name is",
        "soy de ecuador": "i am from ecuador",
        "encantado de conocerte": "pleased to meet you",
        "soy estudiante": "i am a student",
        "tengo veinte anos": "i am twenty years old",
        "vivo en riobamba": "i live in riobamba",
        "estudio ingenieria": "i study engineering",
        "me gusta aprender": "i like to learn",
        "trabajo y estudio": "i work and study",
        "hablo lengua de senas": "i speak sign language",
    },
    "kichwa": {
        "hola": "imanalla", "gracias": "sulpayki", "por favor": "allichu", "si": "ari",
        "no": "mana", "ayuda": "yanapay", "bien": "alli", "perdon": "pampachaway",
        "amigo": "mashi", "chao": "kayakaman",
        "¿esta bien?": "allichu kan",
        "¿que horario tiene?": "ima pachapitak kan",
        "¿que va a pagar?": "imatatak kullkinki",
        "abrir cuenta": "kullki wakaychita paskay",
        "¿donde estudio?": "maypitak yachakurkanki",
        "¿quien me puede ayudar?": "pitak yanapawayta ushan",
        "banco": "kullki wasi",
        "¿como te sientes?": "imashinatak kanki",
        "¿cuanto dinero necesita?": "mashna kullkitatak minishtinki",
        "buenos dias": "alli puncha",
        "¿en que le puedo ayudar?": "imapitak yanapayta ushani",
        "mucho gusto": "kushikuni riksinata",
        "mi nombre es": "ñuka shutika",
        "soy de ecuador": "ñukaka ecuador llaktamantami kani",
        "encantado de conocerte": "kushikuni kanta riksishpa",
        "soy estudiante": "ñukaka yachakukmi kani",
        "tengo veinte anos": "ishkay chunka watayukmi kani",
        "vivo en riobamba": "riobamba llaktapimi kawsani",
        "estudio ingenieria": "yachaykunata yachakuni",
        "me gusta aprender": "yachakuyta munani",
        "trabajo y estudio": "llankani shinallatak yachakuni",
        "hablo lengua de senas": "maki rimayta rimani",
    },
    "shuar": {
        "hola": "penker pujusta", "gracias": "yusmal", "por favor": "wait anentaimsata",
        "si": "ee", "no": "atsa", "ayuda": "yainmak", "bien": "penker",
        "perdon": "tsanurkata", "amigo": "amikru", "chao": "aukartiti",
        "¿esta bien?": "penkerashit",
        "¿que horario tiene?": "urukamtai takakma",
        "¿que va a pagar?": "warik akikta",
        "abrir cuenta": "kuit ukuitai uraimia",
        "¿donde estudio?": "tuin unuimiarma",
        "¿quien me puede ayudar?": "yaksha yainkiat",
        "banco": "kuit jea",
        "¿como te sientes?": "uruk pujam",
        "¿cuanto dinero necesita?": "uruk kuit wakeram",
        "buenos dias": "penker tsawar",
        "¿en que le puedo ayudar?": "warik yainkiat",
        "mucho gusto": "warasjai nekaamu",
        "mi nombre es": "winia naari",
        "soy de ecuador": "wi ecuadornumiaitiat",
        "encantado de conocerte": "nekamuri warasjai",
        "soy estudiante": "wi unuimiatri",
        "tengo veinte anos": "jimiar nawe uwitin ajawai",
        "vivo en riobamba": "riobambanam pujajai",
        "estudio ingenieria": "unuimiatjai",
        "me gusta aprender": "unuimiartasan wakerajai",
        "trabajo y estudio": "takatjai tura unuimiatjai",
        "hablo lengua de senas": "uwei chicham chichajai",
    },
}


def tc(texto, ajustes=None):
    """Texto de la cámara en el idioma elegido."""
    idioma = (ajustes or {}).get("idioma", "es")
    return TEXTOS_CAMARA.get(idioma, {}).get(texto, texto)


def palabra_idioma(palabra, ajustes=None):
    """Palabra detectada en el idioma elegido (conserva MAYÚSCULAS si venía así).
    Usa el idioma de palabras (botones de la cámara) y, si no hay, el de la interfaz."""
    ajustes = ajustes or {}
    idioma = ajustes.get("idioma_palabras") or ajustes.get("idioma", "es")
    tabla = PALABRAS_CAMARA.get(idioma)
    if not tabla or not palabra:
        return palabra
    nueva = tabla.get(_sin_tildes(palabra).lower().strip())
    if nueva is None:
        return palabra
    return nueva.upper() if palabra.isupper() else nueva.capitalize()


 
#                      SESIÓN BASE
 
class SesionBase:
    """Una sesión = un modo o juego. `procesar` dibuja sobre el fotograma."""
    nombre = ""
    config_detector = dict(model_complexity=1, min_detection_confidence=0.7,
                           min_tracking_confidence=0.7, max_num_hands=1)

    def __init__(self, ajustes=None):
        self.ajustes = ajustes if ajustes is not None else {}
        self.voz_activada = True if ajustes is None else bool(ajustes.get("voz", True))
        self.estado_final = None   # (titulo, mensaje, [(texto, valor)], color) cuando termina
        self.estado_texto = ""     # texto corto para la barra de estado

    def procesar(self, fotograma, resultados):
        return fotograma

    def accion(self, nombre):
        """Acciones de los botones de main.py (depurar, limpiar, saltar...)."""

    def resolver(self, opcion):
        """Se llama cuando el usuario elige un botón de la pantalla final."""
        self.estado_final = None

    def poner_voz(self, activada):
        self.voz_activada = bool(activada)
        if not self.voz_activada:
            detener_voz()

    def cerrar(self):
        detener_voz()


 
#                      ABECEDARIO
 
class SesionAbecedario(SesionBase):
    nombre = "abecedario"

    def __init__(self, ajustes=None):
        super().__init__(ajustes)
        self.clasificador = ClasificadorLetras()
        self.estabilizador = EstabilizadorLetra(7, 5)
        self.depuracion = False
        self.ultima_hablada = ""
        self.momento_voz = 0.0
        self.sin_letra = 0

    def accion(self, nombre):
        if nombre == "depurar":
            self.depuracion = not self.depuracion

    def procesar(self, imagen, resultados):
        alto, ancho, _ = imagen.shape
        esc = ancho / 1280.0
        letra = ""
        if resultados.multi_hand_landmarks:
            for puntos in resultados.multi_hand_landmarks:
                dibujar_mano(imagen, puntos)
                xs = [int(p.x * ancho) for p in puntos.landmark]
                ys = [int(p.y * alto) for p in puntos.landmark]
                holgura = int(14 * esc)
                panel_redondeado(imagen, min(xs) - holgura, min(ys) - holgura, max(xs) + holgura,
                                 max(ys) + holgura, alfa=0, radio=int(24 * esc), borde=COLOR_ACENTO)
                letra = self.estabilizador.actualizar(self.clasificador.detectar(puntos, ancho, alto))
        else:
            self.clasificador.reiniciar()
            self.estabilizador.actualizar("")

        self.estado_texto = f"Letra {letra}" if letra else ""

        ahora = time.time()
        if letra:
            self.sin_letra = 0
            if self.voz_activada and letra != self.ultima_hablada and ahora - self.momento_voz > 0.5:
                hablar_letra(letra, idioma=self.ajustes.get("idioma", "es"))
                self.ultima_hablada = letra
                self.momento_voz = ahora
        else:
            self.sin_letra += 1
            if self.sin_letra > 15:
                self.ultima_hablada = ""

        # ---- Interfaz: barra, tarjeta con la letra y (opcional) datos de depuración
        y_barra = barra_titulo(imagen, tc("Abecedario", self.ajustes), self.voz_activada)
        x0, y0 = int(20 * esc), y_barra + int(14 * esc)
        ancho_t, alto_t = int(200 * esc), int(216 * esc)
        centro_x = x0 + ancho_t // 2
        panel_redondeado(imagen, x0, y0, x0 + ancho_t, y0 + alto_t, COLOR_PANEL, 0.62, int(24 * esc), COLOR_BORDE)
        poner_texto(imagen, tc("LETRA DETECTADA", self.ajustes), centro_x, y0 + int(18 * esc), max(11, int(13 * esc)),
                    COLOR_TEXTO_SUAVE, "mt")
        if letra:
            poner_texto(imagen, letra, centro_x, y0 + int(124 * esc), int(150 * esc), COLOR_TEXTO, "mm")
        else:
            poner_texto(imagen, "?", centro_x, y0 + int(124 * esc), int(120 * esc), COLOR_GRIS, "mm")

        if self.depuracion and self.clasificador.datos_depuracion:
            y = y0 + alto_t + int(22 * esc)
            for nombre_dato, valor in self.clasificador.datos_depuracion.items():
                poner_texto(imagen, f"{nombre_dato}: {valor}", x0, y, max(12, int(16 * esc)), (0, 255, 255), "lt")
                y += int(24 * esc)
        return imagen


 
#                      PALABRAS
 
class SesionPalabras(SesionBase):
    nombre = "palabras"
    usa_yolo = True
    config_detector = dict(static_image_mode=False, max_num_hands=2,
                           min_detection_confidence=0.75, min_tracking_confidence=0.75)

    def __init__(self, ajustes=None):
        super().__init__(ajustes)
        self.historial = deque(maxlen=8)
        self.reconocedor = DetectorDinamicoLSEC()
        try:
            from core.sentence_builder import SentenceBuilder
            self.builder = SentenceBuilder(
                on_sentence=lambda frase: hablar(
                    frase,
                    idioma=(self.ajustes.get("idioma_palabras") or self.ajustes.get("idioma", "es")),
                ) if self.voz_activada else None,
                silence_timeout=2.0
            )
        except Exception:
            self.builder = None

    def accion(self, nombre):
        if nombre == "limpiar":
            self.historial.clear()

    def procesar(self, f, resultados):
        alto, ancho, _ = f.shape
        esc = ancho / 1280.0
        lateralidades = []
        if resultados.multi_handedness:
            for h in resultados.multi_handedness:
                lateralidades.append(h.classification[0].label)

        if resultados.multi_hand_landmarks:
            for puntos in resultados.multi_hand_landmarks:
                dibujar_mano(f, puntos)

        self.reconocedor.aspecto = f.shape[1] / f.shape[0]
        disparo_nom, disparo_txt, disparo_conf, nom_mostrado, txt_mostrado, conf_mostrada, guia = self.reconocedor.procesar(
            resultados.multi_hand_landmarks, lateralidades)

        if disparo_txt:
            texto_palabra = palabra_idioma(disparo_txt, self.ajustes)
            idioma_voz = self.ajustes.get("idioma_palabras") or self.ajustes.get("idioma", "es")
            self.historial.appendleft(f"{time.strftime('%H:%M:%S')}  {texto_palabra}")
            self.estado_texto = texto_palabra
            if self.builder and self.ajustes.get("modo_frase", False):
                self.builder.add_word(texto_palabra)
            elif self.voz_activada:
                hablar(texto_palabra, idioma=idioma_voz)

        # ---- Interfaz: barra, tarjeta de la seña y historial
        y_barra = barra_titulo(f, tc("Palabras · LSEC", self.ajustes), self.voz_activada)
        x0, y0 = int(20 * esc), y_barra + int(12 * esc)
        alto_t = int(96 * esc)
        pad = int(24 * esc)
        panel_redondeado(f, x0, y0, ancho - x0, y0 + alto_t, COLOR_PANEL, 0.55, int(20 * esc), COLOR_BORDE)
        if nom_mostrado:
            poner_texto(f, tc("SEÑA DETECTADA", self.ajustes), x0 + pad, y0 + int(14 * esc), max(11, int(13 * esc)),
                        COLOR_TEXTO_SUAVE, "lt")
            poner_texto(f, palabra_idioma(nom_mostrado, self.ajustes), x0 + pad, y0 + int(34 * esc), int(48 * esc), COLOR_TEXTO, "lt")
            ancho_barra = int(220 * esc)
            x_barra = ancho - x0 - pad - ancho_barra
            poner_texto(f, f"{tc('Confianza', self.ajustes)} {int(conf_mostrada * 100)}%", x_barra, y0 + int(22 * esc),
                        int(16 * esc), COLOR_TEXTO, "lt")
            barra_progreso(f, x_barra, y0 + int(54 * esc), ancho_barra, int(10 * esc), conf_mostrada, COLOR_VERDE)
        else:
            poner_texto(f, tc("ESPERANDO SEÑA", self.ajustes), x0 + pad, y0 + int(14 * esc), max(11, int(13 * esc)),
                        COLOR_TEXTO_SUAVE, "lt")
            # Las palabras entre comillas de la pista también van en el idioma elegido
            guia = re.sub(r"'([^']+)'", lambda m: "'" + palabra_idioma(m.group(1), self.ajustes) + "'", guia)
            tam_guia = ajustar_tam(guia, int(22 * esc), ancho - 2 * x0 - 2 * pad)
            poner_texto(f, guia, x0 + pad, y0 + int(46 * esc), tam_guia, COLOR_TEXTO, "lt")

        lineas = list(self.historial)[:5]
        alto_h = int((48 + 26 * max(len(lineas), 1)) * esc)
        ancho_h = int(330 * esc)
        yh = alto - x0 - alto_h
        panel_redondeado(f, x0, yh, x0 + ancho_h, yh + alto_h, COLOR_PANEL, 0.55, int(18 * esc), COLOR_BORDE)
        poner_texto(f, tc("HISTORIAL", self.ajustes), x0 + int(20 * esc), yh + int(12 * esc), max(11, int(13 * esc)),
                    COLOR_TEXTO_SUAVE, "lt")
        if not lineas:
            poner_texto(f, tc("Aún no hay señas", self.ajustes), x0 + int(20 * esc), yh + int(40 * esc), int(17 * esc),
                        COLOR_TEXTO_SUAVE, "lt")
        for n, linea in enumerate(lineas):
            poner_texto(f, linea, x0 + int(20 * esc), yh + int((40 + 26 * n) * esc), int(18 * esc),
                        COLOR_TEXTO if n == 0 else (215, 205, 195), "lt")
        return f


 
#                      FLAPPY SEÑAS
 
class SesionFlappy(SesionBase):
    nombre = "flappy"

    def __init__(self, ajustes=None):
        super().__init__(ajustes)
        self.imagen_pajaro = cargar_imagen_pajaro()
        self.pajaro_escalado = None
        self.reiniciar()

    def reiniciar(self):
        self.nivel = 0
        self.puntos = 0
        self.vidas = VIDAS_FLAPPY
        self.tubos = []
        self.generados = 0
        self.pasados = 0
        self.pajaro_y = None
        self.impulso = 0.0
        self.pinza_anterior = False
        self.invulnerable_hasta = 0.0
        self.pausa_hasta = 0.0
        self.mensaje = ""
        self.mano_vista = False
        self.t_anterior = time.time()
        self.estado_final = None

    def resolver(self, opcion):
        if opcion == "again":
            self.reiniciar()

    def _terminar(self, resultado):
        if resultado == "ganaste":
            self.estado_final = ("🎉 ¡GANASTE! 🎉", f"Completaste todos los niveles.\nPuntos: {self.puntos}",
                                 [("Volver a jugar", "again"), ("Volver", "menu")], "#16A34A")
        else:
            self.estado_final = ("💥 ¡PERDISTE! 💥", f"Te quedaste sin vidas.\nPuntos: {self.puntos}",
                                 [("Volver a jugar", "again"), ("Volver", "menu")], "#E11D2E")

    def procesar(self, f, resultados):
        alto, ancho, _ = f.shape
        f = (f * 0.55).astype(np.uint8)
        ahora = time.time()
        dt = min(ahora - self.t_anterior, 0.05)
        self.t_anterior = ahora
        factor = dt * 60 * (ancho / 1280.0)

        datos = NIVELES_FLAPPY[self.nivel]
        radio = int(alto * 0.035)
        ancho_tubo = int(ancho * 0.07)
        px = int(ancho * 0.25)
        alto_hueco = int(alto * datos["hueco"])
        if self.pajaro_y is None:
            self.pajaro_y = alto / 2
        if self.imagen_pajaro is not None and self.pajaro_escalado is None:
            self.pajaro_escalado = escalar_imagen_pajaro(self.imagen_pajaro, radio * 2 * FACTOR_TAMANO_PAJARO)

        hay_mano, objetivo, pinza = False, self.pajaro_y, False
        if resultados.multi_hand_landmarks:
            p = resultados.multi_hand_landmarks[0].landmark
            hay_mano = True
            DIBUJO.draw_landmarks(f, resultados.multi_hand_landmarks[0], MANOS.HAND_CONNECTIONS)

            def pt(i):
                return np.array([p[i].x * ancho, p[i].y * alto])
            indice, pulgar = pt(INDICE_PUNTA), pt(PULGAR_PUNTA)
            tam = max(np.linalg.norm(pt(MEDIO_NUDILLO) - pt(MUNECA)), 1.0)
            objetivo = float(indice[1])
            pinza = np.linalg.norm(indice - pulgar) / tam < 0.30
            cv2.circle(f, (int(indice[0]), int(indice[1])), 10, (255, 255, 0), 2)

        if hay_mano and not self.mano_vista:
            self.mano_vista = True
            self.pausa_hasta = ahora + 2.0
            self.mensaje = f"NIVEL {self.nivel + 1}"

        en_pausa = ahora < self.pausa_hasta
        jugando = self.mano_vista and hay_mano and not en_pausa and self.estado_final is None

        if self.mano_vista and hay_mano and self.estado_final is None:
            self.pajaro_y += (objetivo - self.pajaro_y) * min(1.0, 0.25 * dt * 60)
            if pinza and not self.pinza_anterior:
                self.impulso = -18.0 * (alto / 720.0)
            self.pinza_anterior = pinza
            self.pajaro_y += self.impulso * dt * 60
            self.impulso *= 0.85 ** (dt * 60)
            self.pajaro_y = max(radio, min(alto - radio, self.pajaro_y))

        if jugando:
            if self.generados < datos["meta"] and \
               (not self.tubos or self.tubos[-1]["x"] < ancho - datos["separacion"] * ancho):
                margen = int(alto * 0.08)
                cy = random.randint(margen + alto_hueco // 2, alto - margen - alto_hueco // 2)
                self.tubos.append({"x": float(ancho + 10), "cy": cy, "pasado": False})
                self.generados += 1

            for t in self.tubos:
                t["x"] -= datos["velocidad"] * factor
                if not t["pasado"] and t["x"] + ancho_tubo < px - radio:
                    t["pasado"] = True
                    self.pasados += 1
                    self.puntos += 10
                if ahora > self.invulnerable_hasta and px + radio > t["x"] and px - radio < t["x"] + ancho_tubo:
                    if self.pajaro_y - radio < t["cy"] - alto_hueco // 2 \
                       or self.pajaro_y + radio > t["cy"] + alto_hueco // 2:
                        self.vidas -= 1
                        self.invulnerable_hasta = ahora + 1.5
                        if self.vidas <= 0:
                            self._terminar("perdiste")
                            break
            self.tubos = [t for t in self.tubos if t["x"] + ancho_tubo > -20]

            if self.estado_final is None and self.pasados >= datos["meta"]:
                self.puntos += 50
                if self.nivel == len(NIVELES_FLAPPY) - 1:
                    self._terminar("ganaste")
                else:
                    self.nivel += 1
                    self.tubos, self.generados, self.pasados = [], 0, 0
                    self.pausa_hasta = ahora + 1.5
                    self.mensaje = f"NIVEL {self.nivel + 1}"

        for t in self.tubos:
            xi, xd = int(t["x"]), int(t["x"]) + ancho_tubo
            bs, bi = t["cy"] - alto_hueco // 2, t["cy"] + alto_hueco // 2
            cv2.rectangle(f, (xi, 0), (xd, bs), (50, 190, 60), -1)
            cv2.rectangle(f, (xi, bi), (xd, alto), (50, 190, 60), -1)
            cv2.rectangle(f, (xi - 6, bs - 22), (xd + 6, bs), (40, 150, 45), -1)
            cv2.rectangle(f, (xi - 6, bi), (xd + 6, bi + 22), (40, 150, 45), -1)

        py = int(self.pajaro_y)
        if not (ahora < self.invulnerable_hasta and int(ahora * 10) % 2 == 0):
            if self.pajaro_escalado is not None:
                dibujar_imagen_transparente(f, self.pajaro_escalado, px, py)
            else:
                cv2.circle(f, (px, py), radio, (0, 220, 255), -1)
                cv2.circle(f, (px, py), radio, (0, 120, 160), 2)
                cv2.circle(f, (px + radio // 3, py - radio // 4), radio // 4, (255, 255, 255), -1)
                cv2.circle(f, (px + radio // 2, py - radio // 4), radio // 8, (0, 0, 0), -1)

        hud_flappy(f, self.nivel + 1, len(NIVELES_FLAPPY), self.puntos, self.pasados,
                   datos["meta"], self.vidas, VIDAS_FLAPPY)
        cv2.putText(f, "Dedo indice = altura | Juntar indice y pulgar = impulso", (15, alto - 15),
                    FUENTE, 0.6, (200, 200, 200), 1)

        if self.estado_final is None:
            if not self.mano_vista or (not hay_mano and not en_pausa):
                cv2.putText(f, "Muestra tu mano para jugar", (ancho // 2 - 260, alto // 2), FUENTE, 1.1, (255, 255, 255), 3)
            elif en_pausa:
                cv2.putText(f, self.mensaje, (ancho // 2 - 150, alto // 2), FUENTE, 2.2, (0, 220, 255), 5)
        self.estado_texto = f"Nivel {self.nivel + 1} · {self.puntos} pts"
        return f


 
#                      FORMA LA PALABRA
 
class SesionFormaPalabra(SesionBase):
    nombre = "forma_palabra"

    def __init__(self, ajustes=None):
        super().__init__(ajustes)
        self.clasificador = ClasificadorLetras()
        self.estabilizador = EstabilizadorLetra(10, 8)
        self.palabra = self._nueva()
        self._reiniciar_palabra()

    def _nueva(self, actual=None):
        return random.choice([p for p in PALABRAS_JUEGO if p != actual])

    def _reiniciar_palabra(self):
        self.posicion = 0
        self.momento_acierto = time.time()
        self.incorrecta = ""
        self.momento_incorrecta = 0.0
        self.estado_final = None
        self.estabilizador.limpiar()
        self.clasificador.reiniciar()

    def accion(self, nombre):
        if nombre == "saltar" and self.estado_final is None:
            self.palabra = self._nueva(self.palabra)
            self._reiniciar_palabra()

    def resolver(self, opcion):
        if opcion == "next":
            self.palabra = self._nueva(self.palabra)
        self._reiniciar_palabra()

    def _dibujar(self, f, letra_actual):
        alto, ancho, _ = f.shape
        esc = ancho / 1280.0
        y_barra = barra_titulo(f, tc("Forma la palabra", self.ajustes))
        margen, y_tarjeta = int(20 * esc), y_barra + int(12 * esc)
        alto_t = int(112 * esc)

        # Tarjeta con la palabra y la letra que toca
        ancho_p = int(380 * esc)
        panel_redondeado(f, margen, y_tarjeta, margen + ancho_p, y_tarjeta + alto_t, COLOR_PANEL, 0.58,
                         int(20 * esc), COLOR_BORDE)
        poner_texto(f, tc("PALABRA", self.ajustes), margen + int(22 * esc), y_tarjeta + int(12 * esc), max(11, int(13 * esc)),
                    COLOR_TEXTO_SUAVE, "lt")
        poner_texto(f, self.palabra, margen + int(22 * esc), y_tarjeta + int(30 * esc), int(44 * esc),
                    COLOR_TEXTO, "lt")
        if self.posicion < len(self.palabra):
            poner_texto(f, f"{tc('Haz la letra', self.ajustes)}: {self.palabra[self.posicion]}", margen + int(22 * esc),
                        y_tarjeta + int(80 * esc), int(22 * esc), COLOR_ACENTO, "lt")

        # Tarjeta con la letra detectada
        ancho_d = int(190 * esc)
        x_d = ancho - margen - ancho_d
        panel_redondeado(f, x_d, y_tarjeta, x_d + ancho_d, y_tarjeta + alto_t, COLOR_PANEL, 0.58,
                         int(20 * esc), COLOR_BORDE)
        poner_texto(f, tc("DETECTADO", self.ajustes), x_d + ancho_d // 2, y_tarjeta + int(12 * esc), max(11, int(13 * esc)),
                    COLOR_TEXTO_SUAVE, "mt")
        if letra_actual:
            poner_texto(f, letra_actual, x_d + ancho_d // 2, y_tarjeta + int(70 * esc), int(72 * esc),
                        COLOR_TEXTO, "mm")

        # Casillas de la palabra
        caja, sep = 130, 25
        total = len(self.palabra) * caja + (len(self.palabra) - 1) * sep
        x0, y0 = (ancho - total) // 2, alto - 260
        for n, letra in enumerate(self.palabra):
            x = x0 + n * (caja + sep)
            if n < self.posicion:
                fondo, borde, texto = (60, 170, 60), (90, 230, 90), (255, 255, 255)
            elif n == self.posicion:
                fondo, borde, texto = (40, 40, 45), (0, 220, 255), (0, 220, 255)
            else:
                fondo, borde, texto = (40, 40, 45), (110, 110, 115), (150, 150, 155)
            cv2.rectangle(f, (x, y0), (x + caja, y0 + caja), fondo, -1)
            cv2.rectangle(f, (x, y0), (x + caja, y0 + caja), borde, 3)
            poner_texto(f, letra, x + caja // 2, y0 + caja // 2, 78, texto, "mm")

        if time.time() - self.momento_incorrecta < 1.2 and self.incorrecta:
            mensaje = f"Incorrecta ({self.incorrecta}) · sigue intentando"
            ancho_m = medir_texto(mensaje, 22)
            panel_redondeado(f, margen, y0 - 66, margen + ancho_m + 48, y0 - 22, COLOR_ROJO, 0.85, 20)
            poner_texto(f, mensaje, margen + 24, y0 - 44, 22, COLOR_TEXTO, "lm")

    def procesar(self, f, resultados):
        alto, ancho, _ = f.shape
        letra = ""
        if resultados.multi_hand_landmarks:
            puntos = resultados.multi_hand_landmarks[0]
            DIBUJO.draw_landmarks(f, puntos, MANOS.HAND_CONNECTIONS)
            letra = self.estabilizador.actualizar(self.clasificador.detectar(puntos, ancho, alto))
        else:
            self.clasificador.reiniciar()
            self.estabilizador.actualizar("")

        ahora = time.time()
        if self.estado_final is None and letra and self.posicion < len(self.palabra) \
           and ahora - self.momento_acierto > 0.8:
            if letra == self.palabra[self.posicion]:
                self.posicion += 1
                self.momento_acierto = ahora
                self.estabilizador.limpiar()
            else:
                self.incorrecta, self.momento_incorrecta = letra, ahora

        self._dibujar(f, letra)
        self.estado_texto = f"Palabra: {self.palabra}"

        if self.posicion >= len(self.palabra) and self.estado_final is None:
            if self.voz_activada:
                hablar(self.palabra.capitalize())
            self.estado_final = ("🎉 ¡FELICITACIONES! 🎉",
                                 f"Has formado correctamente la palabra {self.palabra}.",
                                 [("Siguiente palabra", "next"), ("Jugar de nuevo", "again"),
                                  ("Volver", "menu")], "#16A34A")
        return f


 
#                  JUEGO: FLEXIONES (MediaPipe Pose)
 
class SesionFlexiones(SesionBase):
    """Contador de flexiones con MediaPipe Pose. Una repetición solo cuenta si:
      1) el cuerpo está en posición de plancha (tronco casi horizontal y recto),
      2) las manos están por debajo de los hombros (no son brazos en el aire),
      3) el codo baja de ANGULO_ABAJO y el hombro baja de verdad,
      4) se vuelve a estirar el brazo por completo (ANGULO_ARRIBA),
      5) la repetición dura un tiempo razonable (no es un temblor ni un salto).
    La cámara debe ver a la persona de lado y con el cuerpo casi completo."""
    nombre = "flexiones"
    usa_pose = True   # MotorSesion usa MediaPipe Pose en vez de Hands
    config_detector = dict(model_complexity=1, min_detection_confidence=0.6,
                           min_tracking_confidence=0.6)

    # ---- umbrales ajustables ----
    ANGULO_ARRIBA = 155          # brazo estirado
    ANGULO_ABAJO = 100           # codo flexionado
    INCLINACION_MAX = 40         # grados máximos del tronco respecto a la horizontal
    ALINEACION_MIN = 145         # hombro-cadera-tobillo: cuerpo recto (sin sentarse ni doblarse)
    CAIDA_MIN = 0.15             # el hombro debe bajar >= 15 % del largo del brazo
    DURACION_MIN = 0.35          # segundos mínimos entre bajar y volver a subir
    INTERVALO_MIN = 0.6          # segundos mínimos entre dos flexiones contadas
    TIEMPO_ESTIRADO = 0.4        # segundos con brazos estirados para empezar
    TIEMPO_FLEXION = 0.12        # segundos con el codo flexionado para confirmar la bajada
    TIEMPO_PERDIDA = 1.0         # sin postura válida este tiempo -> se reinicia la fase
    VISIBILIDAD_MIN = 0.6
    VISIBILIDAD_CUERPO = 0.45
    # (hombro, codo, muñeca, cadera, rodilla, tobillo) de cada lado en MediaPipe Pose
    LADOS = {"izquierdo": (11, 13, 15, 23, 25, 27), "derecho": (12, 14, 16, 24, 26, 28)}
    COLOR_LINEA = (80, 220, 60)
    COLOR_PUNTO = (0, 215, 255)

    def __init__(self, ajustes=None):
        super().__init__(ajustes)
        self.reiniciar()

    def reiniciar(self):
        self.contador = 0
        self.fase = None          # None (sin empezar) / "arriba" / "abajo"
        self.angulo = None
        self.t_inicio = None
        self.t_estirado = None
        self.t_flexionado = None
        self.t_bajada = 0.0
        self.t_ultima_cuenta = 0.0
        self.t_ultima_valida = 0.0
        self.y_arriba = None
        self.y_max = 0.0
        self.aviso = ""
        self.aviso_hasta = 0.0
        self.estado_final = None

    def accion(self, nombre):
        if nombre in ("limpiar", "reiniciar"):
            self.reiniciar()

    # ---------- utilidades ----------
    @staticmethod
    def _angulo_tres(a, b, c):
        """Ángulo (grados) en el punto b formado por a-b-c."""
        a, b, c = np.array(a, dtype=float), np.array(b, dtype=float), np.array(c, dtype=float)
        v1, v2 = a - b, c - b
        coseno = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(coseno, -1.0, 1.0))))

    def _avisar(self, texto, segundos=1.6):
        self.aviso = texto
        self.aviso_hasta = time.time() + segundos

    def _validar_postura(self, lm, ids, ancho, alto):
        """Devuelve (ok, motivo, hombro, codo, muneca). Todo en píxeles."""
        i_h, i_c, i_m, i_cad, i_rod, i_tob = ids
        if min(lm[i].visibility for i in (i_h, i_c, i_m)) < self.VISIBILIDAD_MIN:
            return False, "Muestra el brazo completo a la cámara", None, None, None
        pt = lambda i: (lm[i].x * ancho, lm[i].y * alto)
        hombro, codo, muneca = pt(i_h), pt(i_c), pt(i_m)

        if lm[i_cad].visibility < self.VISIBILIDAD_CUERPO:
            return False, "Colócate de lado con el cuerpo completo", hombro, codo, muneca
        cadera = pt(i_cad)
        # tronco casi horizontal (plancha), no de pie ni sentado
        dx, dy = abs(cadera[0] - hombro[0]), abs(cadera[1] - hombro[1])
        if np.degrees(np.arctan2(dy, dx + 1e-6)) > self.INCLINACION_MAX:
            return False, "Ponte en posición de plancha", hombro, codo, muneca
        # cuerpo recto: hombro-cadera-tobillo (o rodilla si no se ve el tobillo)
        if lm[i_tob].visibility >= self.VISIBILIDAD_CUERPO:
            pie = pt(i_tob)
        elif lm[i_rod].visibility >= self.VISIBILIDAD_CUERPO:
            pie = pt(i_rod)
        else:
            return False, "Muestra las piernas en la cámara", hombro, codo, muneca
        if self._angulo_tres(hombro, cadera, pie) < self.ALINEACION_MIN:
            return False, "Mantén el cuerpo recto", hombro, codo, muneca
        # manos apoyadas: la muñeca debe estar por debajo del hombro
        if muneca[1] < hombro[1]:
            return False, "Apoya las manos en el suelo", hombro, codo, muneca
        return True, "", hombro, codo, muneca

    def _actualizar_fase(self, angulo, y_hombro, largo_brazo, ahora):
        if self.fase is None:
            # Para empezar: brazos estirados y quietos un momento
            if angulo > self.ANGULO_ARRIBA:
                if self.t_estirado is None:
                    self.t_estirado = ahora
                elif ahora - self.t_estirado >= self.TIEMPO_ESTIRADO:
                    self.fase, self.y_arriba, self.t_inicio = "arriba", y_hombro, ahora
            else:
                self.t_estirado = None
            return

        if self.fase == "arriba":
            if angulo > self.ANGULO_ARRIBA:
                # referencia de la altura del hombro con los brazos estirados
                self.y_arriba = 0.8 * self.y_arriba + 0.2 * y_hombro
                self.t_flexionado = None
            elif angulo < self.ANGULO_ABAJO:
                if self.t_flexionado is None:
                    self.t_flexionado = ahora
                elif ahora - self.t_flexionado >= self.TIEMPO_FLEXION:
                    self.fase, self.t_bajada, self.y_max = "abajo", ahora, y_hombro
            else:
                self.t_flexionado = None
            return

        # fase "abajo"
        self.y_max = max(self.y_max, y_hombro)
        if angulo > self.ANGULO_ARRIBA:
            duracion = ahora - self.t_bajada
            caida = (self.y_max - self.y_arriba) / max(largo_brazo, 1.0)
            self.fase, self.y_arriba, self.t_flexionado = "arriba", y_hombro, None
            if duracion < self.DURACION_MIN:
                self._avisar("Muy rápido, no contó")
            elif caida < self.CAIDA_MIN:
                self._avisar("Baja más el pecho, no contó")
            elif ahora - self.t_ultima_cuenta < self.INTERVALO_MIN:
                pass   # rebote: se ignora
            else:
                self.contador += 1
                self.t_ultima_cuenta = ahora
                self.aviso = ""
                if self.voz_activada:
                    hablar(str(self.contador))

    def procesar(self, fotograma, resultados):
        f = fotograma
        alto, ancho = f.shape[:2]
        esc = ancho / 1280.0
        ahora = time.time()
        puntos = resultados.pose_landmarks
        motivo = "Colócate de lado con el cuerpo completo a la vista"
        valida = False
        p = None

        if puntos:
            lm = puntos.landmark
            DIBUJO.draw_landmarks(
                f, puntos, POSE.POSE_CONNECTIONS,
                DIBUJO.DrawingSpec(color=self.COLOR_PUNTO, thickness=-1, circle_radius=3),
                DIBUJO.DrawingSpec(color=self.COLOR_LINEA, thickness=2))
            # Se usa el lado que la cámara ve mejor (la persona está de lado)
            ids = max(self.LADOS.values(), key=lambda t: sum(lm[i].visibility for i in t[:4]))
            valida, motivo, hombro, codo, muneca = self._validar_postura(lm, ids, ancho, alto)
            if hombro is not None:
                nuevo = self._angulo_tres(hombro, codo, muneca)
                self.angulo = nuevo if self.angulo is None else 0.6 * self.angulo + 0.4 * nuevo
                p = [tuple(int(v) for v in pt) for pt in (hombro, codo, muneca)]
                color_brazo = self.COLOR_LINEA if valida else COLOR_GRIS
                cv2.line(f, p[0], p[1], color_brazo, max(3, int(6 * esc)), cv2.LINE_AA)
                cv2.line(f, p[1], p[2], color_brazo, max(3, int(6 * esc)), cv2.LINE_AA)
                for pt in p:
                    cv2.circle(f, pt, max(6, int(11 * esc)), (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(f, pt, max(4, int(8 * esc)), self.COLOR_PUNTO, -1, cv2.LINE_AA)
                if valida:
                    largo = np.hypot(hombro[0] - codo[0], hombro[1] - codo[1]) + \
                        np.hypot(codo[0] - muneca[0], codo[1] - muneca[1])
                    self.t_ultima_valida = ahora
                    self._actualizar_fase(self.angulo, hombro[1], largo, ahora)
                    poner_texto(f, f"{int(self.angulo)}°", p[1][0] + int(16 * esc),
                                p[1][1] - int(16 * esc), int(22 * esc), COLOR_TEXTO, "lm")

        if not valida and self.fase is not None and ahora - self.t_ultima_valida > self.TIEMPO_PERDIDA:
            # se perdió la postura: se vuelve a esperar los brazos estirados
            self.fase, self.t_estirado, self.t_flexionado = None, None, None

        # ---- HUD ----
        y_barra = barra_titulo(f, "Flexiones", self.voz_activada)
        poner_texto(f, str(self.contador), ancho // 2, y_barra + int(6 * esc), int(120 * esc), COLOR_TEXTO, "mt")
        poner_texto(f, "FLEXIONES", ancho // 2, y_barra + int(138 * esc), int(18 * esc), COLOR_TEXTO_SUAVE, "mt")

        segundos = int(ahora - self.t_inicio) if self.t_inicio else 0
        x0, x1 = ancho // 2 - int(90 * esc), ancho // 2 + int(90 * esc)
        y0, y1 = alto - int(80 * esc), alto - int(24 * esc)
        panel_redondeado(f, x0, y0, x1, y1, COLOR_PANEL, 0.7, int(20 * esc), COLOR_BORDE)
        poner_texto(f, f"{segundos // 60}:{segundos % 60:02d}", ancho // 2, (y0 + y1) // 2,
                    int(32 * esc), COLOR_TEXTO, "mm")

        if ahora < self.aviso_hasta:
            msg, col = self.aviso, COLOR_ROJO
        elif not valida:
            msg, col = motivo, COLOR_ROJO
        elif self.fase is None:
            msg, col = "Estira los brazos para empezar", COLOR_TEXTO
        else:
            msg, col = ("ARRIBA" if self.fase == "arriba" else "ABAJO"), COLOR_VERDE
        poner_texto(f, msg, ancho // 2, y0 - int(14 * esc), int(22 * esc), col, "ms")

        self.estado_texto = f"Flexiones: {self.contador}"
        return f


 
#                      PIZARRA VIRTUAL INTERACTIVA
 
class SesionPizarra(SesionBase):
    nombre = "pizarra"
    config_detector = dict(model_complexity=1, min_detection_confidence=0.75,
                           min_tracking_confidence=0.75, max_num_hands=2)

    def __init__(self, ajustes=None):
        super().__init__(ajustes)
        from core.whiteboard import (
            WhiteboardState, WhiteboardMode, ModeloCamara,
            update_state, compose_image, draw_figura_preview,
            draw_hud, draw_pizarra_cursor, extraer_manos_mp,
            save_canvas, PALETTE
        )
        self._WS = WhiteboardState
        self._WM = WhiteboardMode
        self._MC = ModeloCamara
        self._update = update_state
        self._compose = compose_image
        self._draw_fig = draw_figura_preview
        self._draw_hud = draw_hud
        self._draw_cursor = draw_pizarra_cursor
        self._extraer_mp = extraer_manos_mp
        self._save = save_canvas
        self._PALETTE = PALETTE

        self.WW, self.WH = 960, 540
        self.state = self._WS(self.WW, self.WH)
        self.state.modo = self._WM.DIBUJO
        self.cam_model = self._MC(self.WW, self.WH)
        self._lock = threading.Lock()
        self.show_hud = True
        self.show_help = True
        self.fps = 30.0
        self._t_prev = time.time()
        self._t_ultimo_trazo = 0.0
        self.aviso = ""
        self._t_aviso = 0.0

    def procesar(self, f, resultados):
        alto, ancho, _ = f.shape
        if ancho != self.WW or alto != self.WH:
            f = cv2.resize(f, (self.WW, self.WH))

        manos = self._extraer_mp(resultados, self.WW, self.WH) if resultados else []
        with self._lock:
            self._update(self.state, manos, self.cam_model)
            out = self._compose(f, self.state)

            if self.state.modo is self._WM.FIGURA and self.state.fig_activa and self.state.fig_actual:
                self._draw_fig(out, self.state.fig_actual, self.state.get_color())

            self._draw_cursor(out, manos, self.state)
            self._ultimo_out = out.copy()

            ahora = time.time()
            dt = max(ahora - self._t_prev, 1e-6)
            fps_inst = 1.0 / dt
            self.fps = (0.9 * self.fps + 0.1 * fps_inst) if self.fps > 0.0 else fps_inst
            self._t_prev = ahora

            if self.aviso and (ahora - self._t_aviso > 3.5):
                self.aviso = ""

            dibujando_activo = (
                self.state.current.mode in ("DRAWING", "ERASING", "FIGURE")
                or self.state.fig_activa
            )
            if dibujando_activo:
                self._t_ultimo_trazo = ahora

            ocultar_por_dibujo = dibujando_activo or (ahora - self._t_ultimo_trazo < 0.6)
            if self.show_hud and not ocultar_por_dibujo:
                self._draw_hud(out, self.state, self.fps, self.show_help, self.aviso)

            modo_str = "Figuras 3D" if self.state.modo is self._WM.FIGURA else "Dibujo Libre"
            self.estado_texto = f"Pizarra: {modo_str}"
        return out

    def accion(self, nombre):
        with self._lock:
            if nombre == "modo_dibujo":
                self.state.set_modo(self._WM.DIBUJO)
            elif nombre == "modo_figura":
                self.state.set_modo(self._WM.FIGURA)
            elif nombre == "alternar_modo":
                self.state.cambiar_modo()
            elif nombre.startswith("color_"):
                try:
                    idx = int(nombre.split("_")[1])
                    self.state.set_color(idx)
                except Exception:
                    pass
            elif nombre == "siguiente_color":
                col_idx = (self.state.color_idx + 1) % len(self._PALETTE)
                self.state.set_color(col_idx)
            elif nombre == "aumentar_pincel":
                self.state.cambiar_grosor(1)
            elif nombre == "reducir_pincel":
                self.state.cambiar_grosor(-1)
            elif nombre == "aumentar_borrador":
                self.state.cambiar_borrador(4)
            elif nombre == "reducir_borrador":
                self.state.cambiar_borrador(-4)
            elif nombre == "limpiar":
                self.state.clear()
            elif nombre == "deshacer":
                self.state.undo_last()
            elif nombre == "guardar":
                full = getattr(self, "_ultimo_out", None)
                n_l, n_c = self._save(self.state.canvas, CARPETA_PROYECTO, full)
                self.aviso = f"¡Captura guardada con éxito! ({n_c})"
                self._t_aviso = time.time()
            elif nombre == "siguiente_figura":
                self.state.figura = self.state.figura.siguiente()
            elif nombre == "toggle_auto_fijar":
                self.state.auto_fijar = not self.state.auto_fijar
            elif nombre == "toggle_hud":
                self.show_hud = not self.show_hud
            elif nombre == "toggle_help":
                self.show_help = not self.show_help


 
#                      FILTROS AR (ESPEJO MÁGICO)
 
class SesionFiltrosAR(SesionBase):
    nombre = "filtros"
    config_detector = dict(model_complexity=1, min_detection_confidence=0.60,
                           min_tracking_confidence=0.60, max_num_hands=2)

    def __init__(self, ajustes=None):
        super().__init__(ajustes)
        from core.ar_filters import FiltrosARProcessor, FILTROS
        self.procesador = FiltrosARProcessor()
        self.procesador.on_enter()
        self.filtros_disponibles = FILTROS

    def procesar(self, f, resultados):
        out = self.procesador.process(f, resultados)
        filtro_nombre = self.filtros_disponibles[self.procesador._filtro_idx]
        self.estado_texto = f"Filtro: {filtro_nombre}"
        return out

    def accion(self, nombre):
        if nombre == "siguiente_filtro":
            self.procesador._filtro_idx = (self.procesador._filtro_idx + 1) % len(self.filtros_disponibles)
            self.procesador._ultimo_cambio = time.time()
            self.procesador._aviso_txt = f"Filtro: {self.filtros_disponibles[self.procesador._filtro_idx]}"
            self.procesador._t_aviso = time.time()
        elif nombre in self.filtros_disponibles:
            self.procesador._filtro_idx = self.filtros_disponibles.index(nombre)
            self.procesador._ultimo_cambio = time.time()
            self.procesador._aviso_txt = f"Filtro: {nombre}"
            self.procesador._t_aviso = time.time()

    def cerrar(self):
        super().cerrar()
        self.procesador.on_exit()


SESIONES = {
    "abecedario": SesionAbecedario,
    "palabras": SesionPalabras,
    "pizarra": SesionPizarra,
    "filtros": SesionFiltrosAR,
    "flappy": SesionFlappy,
    "forma_palabra": SesionFormaPalabra,
    "flexiones": SesionFlexiones,
}


 
#              MOTOR: cámara + MediaPipe en segundo plano
 
class MotorSesion:
    """Una sola cámara. Captura y procesa en un hilo; la interfaz solo pide el
    último fotograma con `ultimo_fotograma()`, así la ventana nunca se congela."""

    def __init__(self, sesion, indice_camara="auto"):
        self.sesion = sesion
        self.indice = indice_camara
        self._camara = None
        self._hilo = None
        self._activo = False
        self._lock = threading.Lock()
        self._frame = None
        self.error = None

    @property
    def activo(self):
        return self._activo

    def iniciar(self):
        """Abre la cámara (en el hilo de la interfaz) y arranca el procesado."""
        self._camara = abrir_camara(self.indice, avisar=False)
        if self._camara is None:
            return False
        self.error = None
        self._activo = True
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()
        return True

    def _bucle(self):
        detector = None
        try:
            if getattr(self.sesion, "usa_pose", False):
                detector = POSE.Pose(**self.sesion.config_detector)
            else:
                detector = crear_detector_manos(**self.sesion.config_detector)
            fps_suave = 0.0
            t_prev_fps = time.time()
            while self._activo:
                ok, imagen = self._camara.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                imagen = cv2.flip(imagen, 1)
                h_img, w_img = imagen.shape[:2]
                if w_img > 640:
                    escala_ai = 640.0 / w_img
                    img_ai = cv2.resize(
                        imagen,
                        (640, max(1, int(h_img * escala_ai))),
                        interpolation=cv2.INTER_NEAREST,
                    )
                else:
                    img_ai = imagen
                rgb_ai = cv2.cvtColor(img_ai, cv2.COLOR_BGR2RGB)
                rgb_ai.flags.writeable = False
                resultados = detector.process(rgb_ai)
                rgb_ai.flags.writeable = True
                imagen = self.sesion.procesar(imagen, resultados)

                ahora_fps = time.time()
                dt_fps = max(ahora_fps - t_prev_fps, 1e-6)
                fps_inst = 1.0 / dt_fps
                fps_suave = (0.90 * fps_suave + 0.10 * fps_inst) if fps_suave > 0.0 else fps_inst
                t_prev_fps = ahora_fps
                cv2.putText(
                    imagen,
                    f"FPS: {fps_suave:.1f}",
                    (max(10, imagen.shape[1] - 145), 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (0, 255, 128),
                    2,
                    cv2.LINE_AA,
                )

                with self._lock:
                    self._frame = imagen
        except Exception as e:  # no tumbar la app si algo falla
            import traceback
            traceback.print_exc()
            self.error = str(e)
        finally:
            self._activo = False
            if detector is not None:
                detector.close()
            if self._camara is not None:
                self._camara.release()
                self._camara = None

    def ultimo_fotograma(self):
        with self._lock:
            return self._frame

    def detener(self):
        self._activo = False
        if self._hilo is not None and self._hilo is not threading.current_thread():
            self._hilo.join(timeout=2.0)
        self._hilo = None
        self._frame = None
        self.sesion.cerrar()


 
#                    INICIAR PROGRAMA
 

def iniciar_programa():
    """Versión sin la interfaz SIGNA (menús simples de Tkinter)."""
    while True:
        opcion = mostrar_menu()
        if opcion is None:
            break
        if opcion == "abecedario":
            modo_abecedario()
        elif opcion == "palabras":
            modo_palabras()
        elif opcion == "juegos":
            while True:
                juego = menu_juegos()
                if juego == "flappy":
                    juego_flappy()
                elif juego == "palabra":
                    juego_forma_palabra()
                else:
                    break
    cerrar_voz()


if __name__ == "__main__":
    iniciar_programa()