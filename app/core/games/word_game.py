"""
Minijuego Forma la Palabra: Práctica interactiva deletreando palabras en lenguaje de señas.
Diseñado con reinicio seguro y liberación de cámara para prevenir cuelgues.
"""

import cv2
import time
import random
from typing import Optional, Tuple
from config.settings import PALABRAS_JUEGO, THEME
from core.hand_tracker import HandTracker
from core.classifier import ClasificadorLetras, EstabilizadorLetra
from utils.camera import abrir_camara_optimizada
from utils.drawing import poner_letra
from utils.tts_engine import get_tts_engine
from ui.dialogs import mostrar_dialogo_resultado


class FormaPalabraGame:
    """Gestor del juego interactivo 'Forma la Palabra'."""

    def __init__(self):
        self.tracker = HandTracker()
        self.clasificador = ClasificadorLetras()
        self.estabilizador = EstabilizadorLetra(ventana=9, minimo_consenso=7)
        self.tts = get_tts_engine()

    def _nueva_palabra(self, actual: Optional[str] = None) -> str:
        opciones = [p for p in PALABRAS_JUEGO if p != actual]
        return random.choice(opciones)

    def jugar(self, parent_window=None):
        """
        Ciclo principal con liberación ordenada de cámara y ventanas antes de diálogos.
        """
        palabra = self._nueva_palabra()

        while True:
            cam = abrir_camara_optimizada(threaded=True)
            if not cam:
                return

            resultado, palabra_jugada = self._partida(cam, palabra)

            # Liberar cámara y cerrar ventanas inmediatamente
            cam.release()
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)

            if resultado == "salir":
                break

            if resultado == "completada":
                self.tts.speak(f"¡Excelente! Formaste la palabra {palabra_jugada}", priority=True)
                opcion = mostrar_dialogo_resultado(
                    "🎉 ¡FELICITACIONES! 🎉",
                    f"Has completado correctamente la palabra '{palabra_jugada}'.",
                    [("Siguiente palabra", "next"),
                     ("Repetir palabra", "again"),
                     ("Volver al menú", "menu")],
                    color_titulo=THEME["yellow_accent"],
                    parent=parent_window
                )

                if opcion == "menu":
                    break
                elif opcion == "next":
                    palabra = self._nueva_palabra(palabra_jugada)
                # Si es 'again', palabra se mantiene y se reinicia la partida limpia

        self.tracker.close()

    def _partida(self, cam, palabra: str) -> Tuple[str, str]:
        pos = 0
        t_ok = 0.0
        letra_mala = ""
        t_mala = 0.0
        self.estabilizador.limpiar()
        self.clasificador.reset()

        def dibujar_tablero(frame, letra_actual: str):
            h, w, _ = frame.shape
            # Barra superior institucional
            cv2.rectangle(frame, (0, 0), (w, 70), (10, 25, 50), -1)
            cv2.putText(frame, "FORMA LA PALABRA | ESPOCH - TI", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            cv2.putText(frame, "S = Saltar Palabra | ESC = Volver", (w - 360, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 210), 1)

            caja, sep = 120, 20
            total_ancho = len(palabra) * caja + (len(palabra) - 1) * sep
            x0 = (w - total_ancho) // 2
            y0 = h - 250

            for i, ch in enumerate(palabra):
                x = x0 + i * (caja + sep)
                if i < pos:
                    # Letra completada (Verde esmeralda / azul politécnico)
                    fondo, borde, txt = (30, 120, 50), (60, 220, 100), (255, 255, 255)
                elif i == pos:
                    # Letra actual activa (Amarillo institucional)
                    fondo, borde, txt = (20, 40, 70), (0, 215, 255), (0, 215, 255)
                else:
                    # Letra pendiente
                    fondo, borde, txt = (20, 30, 45), (60, 80, 110), (140, 150, 170)

                cv2.rectangle(frame, (x, y0), (x + caja, y0 + caja), fondo, -1)
                cv2.rectangle(frame, (x, y0), (x + caja, y0 + caja), borde, 2)
                poner_letra(frame, ch, (x + 28, y0 + 90), 2.4, txt, 5)

            cv2.putText(frame, f"Palabra: {palabra}", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

            if pos < len(palabra):
                cv2.putText(frame, f"Haz la letra: {palabra[pos]}", (20, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)

            if letra_actual:
                cv2.putText(frame, "Detectado:", (w - 240, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
                poner_letra(frame, letra_actual, (w - 90, 125), 2.0, (0, 215, 255), 4)

            if time.time() - t_mala < 1.2 and letra_mala:
                cv2.putText(frame, f"Letra incorrecta: '{letra_mala}' - ¡Sigue intentando!",
                            (x0, y0 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 255), 2)

        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                continue

            h, w, _ = frame.shape
            results = self.tracker.process(frame)

            letra_est = ""
            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0]
                self.tracker.draw_landmarks(frame, lm)
                detectada = self.clasificador.detectar(lm, w, h)
                letra_est = self.estabilizador.actualizar(detectada)
            else:
                self.clasificador.reset()
                self.estabilizador.actualizar("")

            ahora = time.time()
            if letra_est and pos < len(palabra) and (ahora - t_ok > 0.8):
                if letra_est == palabra[pos]:
                    self.tts.speak(letra_est, priority=True)
                    pos += 1
                    t_ok = ahora
                    self.estabilizador.limpiar()
                else:
                    letra_mala = letra_est
                    t_mala = ahora

            dibujar_tablero(frame, letra_est)
            cv2.imshow("SeñaVoz - Forma la Palabra", frame)
            key = cv2.waitKey(1) & 0xFF

            if pos >= len(palabra):
                cv2.waitKey(400)
                return "completada", palabra

            if key == 27:
                return "salir", palabra
            elif key in (ord('s'), ord('S')):
                palabra = self._nueva_palabra(palabra)
                pos = 0
                self.estabilizador.limpiar()
