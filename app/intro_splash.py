"""
intro_splash.py - Intro en vídeo dentro de la MISMA ventana (CustomTkinter / Tkinter)
=====================================================================================
* Fondo blanco inmediato; el vídeo se dibuja en un Label que cubre toda la ventana.
* Un hilo decodifica y redimensiona los fotogramas (OpenCV); el hilo principal solo
  muestra el que toca según un reloj (si va justo, descarta fotogramas: sin tirones).
* Se adapta al redimensionado (el hilo lee siempre el tamaño actual de la ventana).
* Al terminar: crossfade real vídeo -> app (captura de la app con ImageGrab y mezcla
  con Image.blend). Si la captura no es posible, hace fundido a blanco.

Uso:
    intro = IntroVideo(ventana, "intro.mp4", tam=(1280, 720), fade_ms=500)
    intro.iniciar()
    ...construir la interfaz (llamando a intro.lift() tras crear widgets)...
    intro.marcar_listo()      # la transición arranca cuando acaben vídeo e interfaz
"""

import gc
import queue
import threading
import time
import tkinter as tk

import cv2
from PIL import Image, ImageTk

try:
    from PIL import ImageGrab
except ImportError:  # pragma: no cover
    ImageGrab = None


class IntroVideo:
    COLA = 30        # fotogramas máximos en memoria
    PREBUFFER = 20   # fotogramas listos antes de arrancar el reloj

    def __init__(self, ventana, ruta, tam=(1280, 720), fade_ms=500,
                 ajuste="cover", fondo="#FFFFFF", al_terminar=None):
        """ajuste: "cover" (llena la ventana recortando bordes) o "stretch" (deforma)."""
        self.v = ventana
        self.ruta = str(ruta)
        self.fade_ms = max(400, min(600, fade_ms))
        self.ajuste = ajuste
        self.fondo = fondo
        self.al_terminar = al_terminar

        self._tam = tam
        self._q = queue.Queue(maxsize=self.COLA)
        self._stop = threading.Event()
        self._eof = False
        self._error = False
        self._ui_lista = False
        self._listo_t = float("inf")
        self._fotos = []
        gc.collect()
        gc.disable()  # sin pausas del recolector de basura mientras suena la intro
        self._fase = "video"
        self._t0 = None
        self._pendiente = None
        self._ultimo = None
        self._foto = None

        self.label = tk.Label(ventana, bg=fondo, bd=0, highlightthickness=0)
        self.label.place(x=0, y=0, relwidth=1, relheight=1)
        self.label.bind("<Configure>", self._on_resize)

    # ------------------------------------------------------------ API pública
    def iniciar(self):
        threading.Thread(target=self._decodificar, daemon=True).start()
        self.v.after(1, self._tick)

    def marcar_listo(self):
        self.v.update_idletasks()
        self._listo_t = time.perf_counter() + 0.35  # deja asentarse a Tk antes de arrancar
        self._ui_lista = True

    @property
    def terminada(self):
        return self._fase == "fin"

    def lift(self):
        if self._fase != "fin":
            self.label.lift()

    def detener(self):
        self._stop.set()
        gc.enable()

    # ------------------------------------------------------------ hilo de vídeo
    def _on_resize(self, e):
        if e.width > 1 and e.height > 1:
            self._tam = (e.width, e.height)

    def _preparar(self, bgr):
        W, H = self._tam
        h, w = bgr.shape[:2]
        if self.ajuste == "cover":
            s = max(W / w, H / h)
            nw, nh = max(W, round(w * s)), max(H, round(h * s))
            r = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            x0, y0 = (nw - W) // 2, (nh - H) // 2
            r = r[y0:y0 + H, x0:x0 + W]
        else:
            r = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_LINEAR)
        return Image.fromarray(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))

    def _decodificar(self):
        cap = cv2.VideoCapture(self.ruta)
        try:
            if not cap.isOpened():
                self._error = True
                return
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps < 1 or fps > 240:
                fps = 30.0
            i = 0
            while not self._stop.is_set():
                ok, bgr = cap.read()
                if not ok:
                    break
                item = (i / fps, self._preparar(bgr))
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        pass
                i += 1
            if i == 0:
                self._error = True
        except Exception:
            self._error = True
        finally:
            cap.release()
            self._eof = True

    # ------------------------------------------------------------ reproducción
    def _sacar(self):
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None

    def _mostrar(self, img):
        self._ultimo = img
        foto = ImageTk.PhotoImage(img)
        self.label.configure(image=foto)
        self._foto = foto  # evita que el recolector libere la imagen

    def _tick(self):
        if self._fase != "video":
            return
        ahora = time.perf_counter()
        if self._t0 is None:
            # Arranca solo con la interfaz ya construida y el búfer lleno: sin tirones
            if self._ui_lista and ahora >= self._listo_t and (self._q.qsize() >= self.PREBUFFER or self._eof):
                self._pendiente = self._sacar()
                if self._pendiente is not None:
                    self._t0 = ahora
        nuevo = None
        if self._t0 is not None:
            t = ahora - self._t0
            while True:
                if self._pendiente is None:
                    self._pendiente = self._sacar()
                if self._pendiente is None or self._pendiente[0] > t:
                    break
                nuevo = self._pendiente[1]  # si vamos tarde, se descartan los viejos
                self._pendiente = None
        if nuevo is not None:
            self._mostrar(nuevo)
        if self._eof and self._pendiente is None and self._q.empty():
            self._fase = "espera"
            self._esperar_listo()
            return
        self.v.after(5, self._tick)

    # ------------------------------------------------------------ transición
    def _esperar_listo(self):
        if self._ui_lista:
            self._transicion()
        else:
            self.v.after(30, self._esperar_listo)

    def _capturar_app(self):
        """Captura la app ya construida (debajo de la intro). None si no se puede."""
        if ImageGrab is None:
            return None
        try:
            self.label.place_forget()
            self.v.update()
            x, y = self.v.winfo_rootx(), self.v.winfo_rooty()
            w, h = self.v.winfo_width(), self.v.winfo_height()
            img = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True).convert("RGB")
            return img
        except Exception:
            return None
        finally:
            self.label.place(x=0, y=0, relwidth=1, relheight=1)
            self.label.lift()
            self.v.update_idletasks()

    def _transicion(self):
        if self._error or self._ultimo is None:
            self._terminar()
            return
        tam = self._tam
        destino = self._capturar_app()
        destino = destino.resize(tam) if destino else Image.new("RGB", tam, self.fondo)
        self._origen = self._ultimo.resize(tam) if self._ultimo.size != tam else self._ultimo
        self._destino = destino
        # Se calculan TODOS los fotogramas del fade antes de empezar (pantalla estática:
        # no se nota). Durante el fade solo se cambia de imagen: cuesta casi nada.
        n = 12
        self._fotos = []
        for i in range(1, n + 1):
            p = i / n
            e = p * p * (3 - 2 * p)  # ease in-out
            self._fotos.append(ImageTk.PhotoImage(Image.blend(self._origen, self._destino, e)))
        self._fase = "fade"
        self._ult_i = -1
        self._tf = time.perf_counter()
        self._fade()

    def _fade(self):
        p = (time.perf_counter() - self._tf) / (self.fade_ms / 1000.0)
        if p >= 1:
            self._terminar()
            return
        i = min(len(self._fotos) - 1, int(p * len(self._fotos)))
        if i != self._ult_i:
            self._ult_i = i
            self.label.configure(image=self._fotos[i])
        self.v.after(4, self._fade)

    def _terminar(self):
        self._fase = "fin"
        self._stop.set()
        gc.enable()
        self.label.place_forget()
        self.label.destroy()
        self._foto = self._ultimo = self._origen = self._destino = None
        self._fotos = []
        if self.al_terminar:
            self.al_terminar()