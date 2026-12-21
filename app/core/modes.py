"""
Controladores de los modos principales de visión:
- Modo Abecedario: letra por letra; la voz se dispara UNA vez por letra confirmada
  (por transición), nunca en cada frame, y siempre en el hilo del TTS.
- Modo Palabras/Frases: reconocimiento BIMANUAL (ambas manos a la vez).

Mejoras estructurales:
- `_sesion_vision` garantiza liberar cámara, MediaPipe y ventanas aunque ocurra una excepción.
- Si la cámara no entrega frame, el bucle sigue atendiendo cv2.waitKey (la ventana no se
  congela ni queda "No responde").
"""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Callable, Deque, Dict, Iterator, Optional, Tuple

import cv2
import numpy as np

from core.classifier import ClasificadorLetras, EstabilizadorLetra
from core.hand_tracker import HandTracker
from core.word_recognizer import ReconocedorPalabras
from utils.camera import CameraCapture, abrir_camara_optimizada
from utils.drawing import (
    dibujar_caja_mano,
    dibujar_historial,
    dibujar_panel_superior,
    poner_letra,
)
from utils.tts_engine import get_tts_engine

logger = logging.getLogger(__name__)

COLOR_MANO = {"Left": (255, 180, 0), "Right": (0, 180, 255)}   # BGR


# ── Utilidades compartidas ────────────────────────────────────────────────
@contextmanager
def _sesion_vision(max_manos: int) -> Iterator[Tuple[Optional[CameraCapture], Optional[HandTracker]]]:
    """Abre cámara + tracker y los libera siempre, incluso ante excepciones."""
    cam = abrir_camara_optimizada(threaded=True)
    if cam is None:
        logger.error("No se pudo abrir la cámara.")
        yield None, None
        return
    tracker = HandTracker(max_num_hands=max_manos)
    try:
        yield cam, tracker
    finally:
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)


def _leer_frame(cam: CameraCapture) -> Optional[np.ndarray]:
    """Frame en orientación normal o None si la cámara no entregó uno nuevo."""
    ok, frame = cam.read()
    if not ok or frame is None:
        return None
    return frame


def _agrupar_manos(results: Any) -> Dict[str, Any]:
    """Convierte multi_hand_landmarks en {'Left': lm, 'Right': lm} resolviendo duplicados."""
    manos: Dict[str, Any] = {}
    landmarks = results.multi_hand_landmarks or []
    etiquetas = results.multi_handedness or []
    for i, hl in enumerate(landmarks):
        etiqueta = etiquetas[i].classification[0].label if i < len(etiquetas) else "Right"
        if etiqueta in manos:                       # dos manos con la misma etiqueta
            etiqueta = "Left" if etiqueta == "Right" else "Right"
        manos[etiqueta] = hl
    return manos


class AnunciadorLetra:
    """
    Dispara la voz solo cuando CAMBIA la letra confirmada.
    Para repetir la misma letra hay que soltarla (≥ N frames sin letra) y volver a hacerla.
    """

    def __init__(self, hablar: Callable[[str], Any], frames_liberacion: int = 8) -> None:
        self._hablar = hablar
        self._frames_lib = frames_liberacion
        self._ultima = ""
        self._vacios = 0

    def actualizar(self, letra: str) -> bool:
        if letra:
            self._vacios = 0
            if letra != self._ultima:
                self._ultima = letra
                self._hablar(letra)
                return True
            return False
        self._vacios += 1
        if self._vacios >= self._frames_lib:
            self._ultima = ""
        return False

    def reset(self) -> None:
        self._ultima = ""
        self._vacios = 0


# ── Modo Abecedario ───────────────────────────────────────────────────────
def ejecutar_modo_abecedario() -> None:
    """Reconocimiento del abecedario completo con pronunciación no bloqueante."""
    tts = get_tts_engine()

    with _sesion_vision(max_manos=1) as (cam, tracker):
        if cam is None:
            return

        clasificador = ClasificadorLetras()
        estabilizador = EstabilizadorLetra(ventana=7, minimo_consenso=5)
        anunciador = AnunciadorLetra(lambda l: tts.speak(l, cooldown=0.0, priority=True))
        debug = False

        while True:
            frame = _leer_frame(cam)
            if frame is None:
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue

            h, w, _ = frame.shape
            results = tracker.process(frame)

            letra = ""
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                tracker.draw_landmarks(frame, hand_landmarks)
                dibujar_caja_mano(frame, hand_landmarks, color=(0, 220, 100))
                detectada = clasificador.detectar(hand_landmarks, w, h)
                letra = estabilizador.actualizar(detectada)
            else:
                clasificador.reset()
                estabilizador.actualizar("")

            anunciador.actualizar(letra)          # encola 1 vez por letra; no bloquea

            dibujar_panel_superior(frame, "ABECEDARIO (A-Z + N)", tts.is_enabled(), cam.get_fps())
            if letra:
                poner_letra(frame, letra, (45, 175), 4.5, (0, 0, 255), 7)

            if debug and clasificador.info:
                y0 = 220
                for clave, valor in clasificador.info.items():
                    cv2.putText(frame, f"{clave}: {valor}", (20, y0),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
                    y0 += 24

            cv2.putText(frame, "D = Depurar/Calibrar  |  V = Alternar Voz  |  ESC = Volver al Menu",
                        (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.imshow("SeñaVoz - Modo Abecedario", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key in (ord("d"), ord("D")):
                debug = not debug
            elif key in (ord("v"), ord("V")):
                tts.toggle()


# ── Modo Palabras (bimanual) ──────────────────────────────────────────────
def ejecutar_modo_palabras() -> None:
    """
    Reconocimiento de palabras y frases con AMBAS manos.

    Cada gesto confirmado se pronuncia al instante.
    Controles:  V → voz   |   C → limpiar historial   |   ESC → volver al menú
    """
    tts = get_tts_engine()

    with _sesion_vision(max_manos=2) as (cam, tracker):
        if cam is None:
            return

        reconocedor = ReconocedorPalabras()
        historial: Deque[str] = deque(maxlen=8)
        sena_actual = ""
        confianza_actual = 0.0

        while True:
            frame = _leer_frame(cam)
            if frame is None:
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue

            h, w, _ = frame.shape
            results = tracker.process(frame)
            manos = _agrupar_manos(results)

            for etiqueta, hl in manos.items():
                tracker.draw_landmarks(frame, hl)
                dibujar_caja_mano(frame, hl, color=COLOR_MANO.get(etiqueta, (0, 180, 255)))

            resultado = reconocedor.procesar(manos, w, h) if manos else None
            if resultado is None:
                reconocedor.procesar({}, w, h)    # limpia historiales de movimiento
            else:
                if len(manos) == 2:               # línea de relación entre ambas palmas
                    p = [(int(hl.landmark[9].x * w), int(hl.landmark[9].y * h)) for hl in manos.values()]
                    cv2.line(frame, p[0], p[1], (255, 255, 255), 1, cv2.LINE_AA)

                if resultado.nuevo and resultado.texto:
                    sena_actual = resultado.nombre + ("  [2 manos]" if resultado.compuesto else "")
                    confianza_actual = resultado.confianza
                    historial.appendleft(f"{time.strftime('%H:%M:%S')}  {resultado.texto}")
                    tts.speak(resultado.texto, cooldown=0.0, priority=True)

            dibujar_panel_superior(frame, "MODO PALABRAS Y FRASES (2 MANOS)", tts.is_enabled(), cam.get_fps())

            if sena_actual:
                cv2.putText(frame, f"Seña: {sena_actual}", (20, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Confianza: {int(confianza_actual * 100)}%", (20, 148),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 100), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, "Esperando seña...", (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (160, 160, 170), 1, cv2.LINE_AA)

            if resultado is not None:
                txt = f"Manos: {resultado.n_manos}  " + " ".join(
                    f"{k[0]}:{v}" for k, v in resultado.dedos_por_mano.items())
                cv2.putText(frame, txt, (w - 300, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

            dibujar_historial(frame, historial)
            cv2.imshow("SeñaVoz - Modo Palabras", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key in (ord("v"), ord("V")):
                tts.toggle()
            elif key in (ord("c"), ord("C")):
                historial.clear()
                sena_actual = ""
                reconocedor.reset()
