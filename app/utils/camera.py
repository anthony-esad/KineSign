"""
Gestor de captura de cámara multiplataforma de alta velocidad y cero lag — v3.0

Novedades de optimización extrema:
───────────────────────────────────
• Captura multihilo asíncrona dedicada (Threaded Video Capture):
    La lectura de fotogramas (cap.read()) se ejecuta en un hilo secundario continuo
    (daemon=True), manteniendo siempre disponible el último fotograma capturado.
    El hilo principal de la interfaz y los módulos de visión obtienen el frame de forma
    inmediata sin esperar por la E/S de la cámara, duplicando los FPS reales.
• Configuración de hardware en OpenCV:
    - En Windows, fuerza el backend cv2.CAP_DSHOW para acceso directo sin latencia.
    - Configura el códec MJPG (cv2.VideoWriter_fourcc(*'MJPG')) para descompresión acelerada por hardware.
    - Fija el objetivo a 60 FPS (cv2.CAP_PROP_FPS) y reduce el buffer interno a 1
      (cv2.CAP_PROP_BUFFERSIZE, 1) para eliminar latencia en cámaras USB e IP.
• Soporte completo de cámaras locales, celulares e IP (DroidCam, IP Webcam, RTSP/HTTP).
• Fallback automático resiliente a cámara 0 si la fuente solicitada no responde.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

# Optimizar opciones de red en FFmpeg para cero latencia y máxima fluidez en cámaras IP/móvil
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0"

from config.settings import (
    BASE_DIR,
    CAMERA_BUFFER_SIZE,
    CAMERA_INDEX,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    TARGET_FPS,
    USE_DSHOW,
    USE_MJPG,
)

logger = logging.getLogger(__name__)

# ── Constantes ────────────────────────────────────────────────────────────────
_ESPERA_FRAME_S: float = 0.08   # Timeout de espera sin bloquear el bucle de UI
MAX_PROCESS_W: int = 640        # Resolución de downscale para procesamiento auxiliar
MAX_PROCESS_H: int = 480
_MAX_CAM_SCAN: int = 4          # Cámaras locales a escanear


# ── Lector de configuración de cámara IP (celular) ────────────────────────────

def leer_config_camara_ip(ruta_archivo: Optional[Path] = None) -> Optional[Union[str, int]]:
    """
    Lee la IP o URL de la cámara configurada en 'ip_camara.txt'.
    Retorna str (URL RTSP/HTTP) o int (índice), o None si no hay configuración activa.
    """
    if ruta_archivo is None:
        ruta_archivo = BASE_DIR / "ip_camara.txt"

    if not ruta_archivo.exists():
        return None

    try:
        with open(ruta_archivo, "r", encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()
                if not linea or linea.startswith("#"):
                    continue

                if linea.isdigit():
                    return int(linea)

                if "://" in linea:
                    if linea.startswith("http://") and (linea.count("/") == 2 or (linea.count("/") == 3 and linea.endswith("/"))):
                        linea = linea.rstrip("/") + "/video"
                    return linea

                partes = linea.split(":")
                if len(partes) == 2:
                    ip, puerto = partes[0].strip(), partes[1].strip().rstrip("/")
                    if puerto == "4747":
                        return f"http://{ip}:4747/video"
                    return f"http://{ip}:{puerto}/video"
                elif len(partes) == 1:
                    return f"http://{linea}:8080/video"

                return linea
    except Exception as exc:
        logger.warning("Error al leer %s: %s", ruta_archivo, exc)

    return None


# ── Utilidades de hardware de video ───────────────────────────────────────────

def _abrir_cap(
    source: Union[int, str],
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    target_fps: int = TARGET_FPS,
) -> Optional[cv2.VideoCapture]:
    """
    Abre un cv2.VideoCapture aplicando configuración optimizada de hardware.
    En Windows usa cv2.CAP_DSHOW con fallback a CAP_ANY para cámaras locales.
    """
    is_local = isinstance(source, int)
    is_windows = sys.platform.startswith("win") or os.name == "nt"

    cap = None
    if is_local:
        if is_windows and USE_DSHOW:
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
    else:
        # Fuentes IP (RTSP / HTTP)
        cap = cv2.VideoCapture(source)

    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        return None

    # Configuración de aceleración y propiedades
    try:
        if is_local:
            if USE_MJPG:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, target_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, CAMERA_BUFFER_SIZE)
        else:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception as exc:
        logger.debug("Aviso al aplicar propiedades en cámara: %s", exc)

    return cap


def _escanear_camaras_locales(max_idx: int = _MAX_CAM_SCAN) -> list[int]:
    """Devuelve los índices de cámaras locales disponibles."""
    disponibles = []
    for i in range(max_idx):
        cap = _abrir_cap(i)
        if cap is not None:
            ok, _ = cap.read()
            cap.release()
            if ok:
                disponibles.append(i)
    return disponibles


# ── Selector interactivo de cámara ────────────────────────────────────────────

def selector_camara() -> Union[int, str]:
    """
    Obtiene la fuente de video para el sistema.
    Conexión inmediata si existe 'ip_camara.txt'; si no, menú interactivo.
    """
    cfg_ip = leer_config_camara_ip()
    if cfg_ip is not None:
        print("\n" + "=" * 65)
        print("  [IP] CAMARA DE CELULAR DETECTADA (ip_camara.txt)")
        print(f"  -> Conectando inmediatamente a: {cfg_ip}")
        print("=" * 65 + "\n")
        logger.info("Cámara IP cargada desde ip_camara.txt: %s", cfg_ip)
        return cfg_ip

    print("\n" + "=" * 60)
    print("  SELECTOR DE FUENTE DE VÍDEO — Anti Gravity")
    print("=" * 60)
    print("\n  [TIP] Puedes ingresar la IP de tu celular en 'ip_camara.txt'")
    print("        para conectarte directamente sin este selector.")

    print("\n[*] Escaneando cámaras locales …")
    locales = _escanear_camaras_locales()

    if locales:
        print(f"\n  Cámaras USB/integradas detectadas: {locales}")
        for idx in locales:
            etiqueta = "(integrada)" if idx == 0 else f"(externa #{idx})"
            print(f"    [{idx}] Cámara {etiqueta}")
    else:
        print("\n  No se detectaron cámaras locales.")

    print("\n  [IP] Usar URL de red (RTSP / HTTP) — celular, IP cam …")
    print("    · IP Webcam (Android) : http://192.168.1.X:8080/video")
    print("    · DroidCam            : http://192.168.1.X:4747/video")

    print("\n" + "-" * 60)
    opcion = input(
        "  Escribe el índice de cámara (0, 1 …) o URL completa\n"
        "  [Enter = cámara 0 por defecto]: "
    ).strip()

    if opcion == "":
        return 0

    try:
        return int(opcion)
    except ValueError:
        return opcion


# ── Clase Principal de Captura Multihilo Asíncrona ────────────────────────────

class CameraCapture:
    """
    Captura de video multihilo de alto rendimiento y cero lag.
    El método cap.read() se ejecuta en un bucle continuo en un hilo daemon secundario,
    sobrescribiendo de manera thread-safe el fotograma más reciente.
    Los métodos read() y read_for_processing() nunca esperan por el bus I/O de la cámara.
    """

    def __init__(
        self,
        source: Union[int, str] = CAMERA_INDEX,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        threaded: bool = True,
        process_w: int = MAX_PROCESS_W,
        process_h: int = MAX_PROCESS_H,
        scale_display: bool = False,
        fallback_index: int = 0,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.threaded = threaded
        self.process_w = process_w
        self.process_h = process_h
        self.scale_display = scale_display
        self.fallback_index = fallback_index

        self.cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._grabbed: bool = False
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._nuevo_frame = threading.Event()
        self._fallback_activo: bool = False

        # Métricas de FPS en tiempo real suavizado
        self.fps: float = 0.0
        self._fps_count: int = 0
        self._fps_t0: float = time.time()
        self._t_last_read: float = time.monotonic()

    def start(self) -> bool:
        """Abre la cámara e inicia el hilo de captura asíncrono."""
        ok = self._intentar_abrir(self.source)
        if not ok and self.source != self.fallback_index:
            print(
                f"\n[!] No se pudo conectar a '{self.source}'.\n"
                f"    -> Fallback automatico a la camara {self.fallback_index}.\n"
            )
            logger.warning("Fallo en '%s'. Usando fallback índice %d.", self.source, self.fallback_index)
            self._fallback_activo = True
            ok = self._intentar_abrir(self.fallback_index)

        if not ok:
            logger.error("No se pudo inicializar ninguna fuente de video.")
            return False

        if self.threaded:
            self._running = True
            self._thread = threading.Thread(
                target=self._capture_worker,
                daemon=True,
                name="CameraCapture-Worker"
            )
            self._thread.start()

        return True

    def _intentar_abrir(self, source: Union[int, str]) -> bool:
        """Abre el stream y verifica que entregue fotogramas válidos."""
        cap = _abrir_cap(source, self.width, self.height)
        if cap is None:
            return False

        grabbed, frame = cap.read()
        if not grabbed or frame is None:
            cap.release()
            return False

        with self._lock:
            self.cap = cap
            self._grabbed = grabbed
            self._frame = frame

        return True

    def _capture_worker(self) -> None:
        """
        Hilo secundario dedicado: lee continuamente de la cámara a máxima velocidad,
        evitando saturación de buffers de hardware y entregando siempre el último frame.
        """
        while self._running:
            cap = self.cap
            if cap is None or not cap.isOpened():
                time.sleep(0.01)
                continue

            grabbed, frame = cap.read()
            if grabbed and frame is not None:
                # Si la resolución de la cámara externa o IP excede el objetivo,
                # se ajusta en el hilo worker para liberar de carga al hilo de interfaz.
                if frame.shape[1] > self.width or frame.shape[0] > self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

                with self._lock:
                    self._grabbed = True
                    self._frame = frame
                self._nuevo_frame.set()
            else:
                time.sleep(0.001)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Obtiene de inmediato el último fotograma capturado (Cero Espera I/O).
        Retorna (True, frame) o (False, None).
        """
        ok, frame = self._obtener_ultimo_frame()
        if not ok or frame is None:
            return False, None

        if self.scale_display:
            frame = self._resize_auxiliar(frame)

        self._calcular_fps()
        return True, frame

    def read_for_processing(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Devuelve el último frame redimensionado para módulos auxiliares que
        requieran downscale previo.
        """
        ok, frame = self._obtener_ultimo_frame()
        if not ok or frame is None:
            return False, None

        self._calcular_fps()
        return True, self._resize_auxiliar(frame)

    def _obtener_ultimo_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.threaded:
            if not self._nuevo_frame.wait(_ESPERA_FRAME_S):
                # Si hay breve fluctuación de red Wi-Fi, devuelve el último frame existente
                with self._lock:
                    if self._grabbed and self._frame is not None:
                        return True, self._frame
                return False, None

            self._nuevo_frame.clear()
            with self._lock:
                ok = self._grabbed
                frame = self._frame
            if not ok or frame is None:
                return False, None
            return True, frame

        # Modo síncrono fallback
        if self.cap is not None and self.cap.isOpened():
            return self.cap.read()
        return False, None

    def _resize_auxiliar(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= self.process_w and h <= self.process_h:
            return frame
        scale = min(self.process_w / w, self.process_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    def _calcular_fps(self) -> None:
        self._fps_count += 1
        elapsed = time.time() - self._fps_t0
        if elapsed >= 0.4:
            self.fps = round(self._fps_count / elapsed, 1)
            self._fps_count = 0
            self._fps_t0 = time.time()

    def get_fps(self) -> float:
        """Devuelve los FPS reales medidos de lectura."""
        return self.fps

    @property
    def grabbed(self) -> bool:
        with self._lock:
            return self._grabbed

    @property
    def frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame

    @property
    def es_fallback(self) -> bool:
        return self._fallback_activo

    def release(self) -> None:
        """Detiene el hilo worker y libera el dispositivo de captura."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "CameraCapture":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def info(self) -> str:
        src = f"fallback(cam {self.fallback_index})" if self._fallback_activo else str(self.source)
        return f"CameraCapture(src={src}, res={self.width}x{self.height}, fps={self.fps})"


# ── Función de conveniencia ───────────────────────────────────────────────────

def abrir_camara_optimizada(
    source: Optional[Union[int, str]] = None,
    threaded: bool = True,
    process_w: int = MAX_PROCESS_W,
    process_h: int = MAX_PROCESS_H,
) -> Optional[CameraCapture]:
    """Crea e inicializa una instancia optimizada de CameraCapture."""
    if source is None:
        cfg = leer_config_camara_ip()
        source = cfg if cfg is not None else CAMERA_INDEX

    cam = CameraCapture(
        source=source,
        threaded=threaded,
        process_w=process_w,
        process_h=process_h,
    )
    if not cam.start():
        return None
    return cam
