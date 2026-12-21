"""
Minijuego Flappy Señas: Control del ave mediante la posición del dedo índice y pinza.
Diseñado con liberación segura de recursos para evitar congelamientos al reiniciar.
"""

import cv2
import time
import random
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from config.gestures import NIVELES_FLAPPY
from config.settings import VIDAS_FLAPPY, THEME
from core.hand_tracker import HandTracker
from utils.camera import abrir_camara_optimizada
from ui.dialogs import mostrar_dialogo_resultado


class FlappySenasGame:
    """Implementación orientada a objetos del juego Flappy Señas."""

    def __init__(self):
        self.tracker = HandTracker()

    def jugar(self, parent_window=None):
        """
        Ciclo principal del juego.
        Garantiza la liberación de la cámara y destrucción de ventanas OpenCV
        antes de mostrar cualquier diálogo, evitando congelamientos al reiniciar.
        """
        while True:
            cam = abrir_camara_optimizada(threaded=True)
            if not cam:
                return

            resultado, puntos = self._partida(cam)

            # 1. Liberar la cámara inmediatamente para que DirectShow no se bloquee
            cam.release()

            # 2. Cerrar ventanas de OpenCV y purgar eventos pendientes
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)

            if resultado == "salir":
                break

            # 3. Mostrar diálogo modal vinculado al parent sin colgar Tkinter
            if resultado == "ganaste":
                opcion = mostrar_dialogo_resultado(
                    "🎉 ¡GANASTE! 🎉",
                    f"¡Has superado todos los niveles con éxito!\nPuntuación final: {puntos} pts",
                    [("Volver a jugar", "again"), ("Volver al menú", "menu")],
                    color_titulo=THEME["yellow_accent"],
                    parent=parent_window
                )
            else:
                opcion = mostrar_dialogo_resultado(
                    "💥 ¡PERDISTE! 💥",
                    f"Te has quedado sin vidas.\nPuntuación obtenida: {puntos} pts",
                    [("Volver a jugar", "again"), ("Volver al menú", "menu")],
                    color_titulo="#f87171",
                    parent=parent_window
                )

            # Si no elige 'again', sale al menú principal
            if opcion != "again":
                break

        self.tracker.close()

    def _partida(self, cam) -> Tuple[str, int]:
        nivel_i = 0
        puntos = 0
        vidas = VIDAS_FLAPPY
        tubos: List[Dict[str, Any]] = []
        generados = 0
        pasados = 0
        bird_y: Optional[float] = None
        impulso = 0.0
        pinza_prev = False
        invul_hasta = 0.0
        pausa_hasta = 0.0
        mensaje = ""
        mano_vista = False
        t_prev = time.time()

        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                continue

            h, w, _ = frame.shape

            results = self.tracker.process(frame)
            frame = (frame * 0.55).astype(np.uint8)

            ahora = time.time()
            dt = min(ahora - t_prev, 0.05)
            t_prev = ahora
            k = dt * 60 * (w / 1280.0)

            nv = NIVELES_FLAPPY[nivel_i]
            radio = int(h * 0.035)
            ancho_tubo = int(w * 0.07)
            bird_x = int(w * 0.25)
            hueco = int(h * nv["hueco"])

            if bird_y is None:
                bird_y = h / 2

            mano = False
            objetivo = bird_y
            pinza = False

            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0]
                mano = True
                self.tracker.draw_landmarks(frame, lm)

                punta = np.array([lm.landmark[8].x * w, lm.landmark[8].y * h])
                pulgar = np.array([lm.landmark[4].x * w, lm.landmark[4].y * h])
                base = np.array([lm.landmark[0].x * w, lm.landmark[0].y * h])
                medio = np.array([lm.landmark[9].x * w, lm.landmark[9].y * h])

                tam = max(float(np.linalg.norm(medio - base)), 1.0)
                objetivo = float(punta[1])
                pinza = float(np.linalg.norm(punta - pulgar)) / tam < 0.30

                cv2.circle(frame, (int(punta[0]), int(punta[1])), 10, (255, 255, 0), 2)

            if mano and not mano_vista:
                mano_vista = True
                pausa_hasta = ahora + 2.0
                mensaje = f"NIVEL {nivel_i + 1}"

            en_pausa = ahora < pausa_hasta
            jugando = mano_vista and mano and not en_pausa

            if mano_vista and mano:
                bird_y += (objetivo - bird_y) * min(1.0, 0.25 * dt * 60)
                if pinza and not pinza_prev:
                    impulso = -18.0 * (h / 720.0)
                pinza_prev = pinza
                bird_y += impulso * dt * 60
                impulso *= 0.85 ** (dt * 60)
                bird_y = max(radio, min(h - radio, bird_y))

            if jugando:
                if generados < nv["meta"] and (not tubos or tubos[-1]["x"] < w - nv["sep"] * w):
                    margen = int(h * 0.08)
                    gy = random.randint(margen + hueco // 2, h - margen - hueco // 2)
                    tubos.append({"x": float(w + 10), "gy": gy, "pasado": False})
                    generados += 1

                for t in tubos:
                    t["x"] -= nv["vel"] * k
                    if not t["pasado"] and t["x"] + ancho_tubo < bird_x - radio:
                        t["pasado"] = True
                        pasados += 1
                        puntos += 10

                    if ahora > invul_hasta and bird_x + radio > t["x"] and bird_x - radio < t["x"] + ancho_tubo:
                        if bird_y - radio < t["gy"] - hueco // 2 or bird_y + radio > t["gy"] + hueco // 2:
                            vidas -= 1
                            invul_hasta = ahora + 1.5
                            if vidas <= 0:
                                return "perdiste", puntos

                tubos = [t for t in tubos if t["x"] + ancho_tubo > -20]

                if pasados >= nv["meta"]:
                    puntos += 50
                    if nivel_i == len(NIVELES_FLAPPY) - 1:
                        return "ganaste", puntos
                    nivel_i += 1
                    tubos, generados, pasados = [], 0, 0
                    pausa_hasta = ahora + 1.5
                    mensaje = f"NIVEL {nivel_i + 1}"

            # Dibujo de tubos (con colores institucionales)
            for t in tubos:
                x0, x1 = int(t["x"]), int(t["x"]) + ancho_tubo
                top = t["gy"] - hueco // 2
                bot = t["gy"] + hueco // 2
                cv2.rectangle(frame, (x0, 0), (x1, top), (30, 80, 180), -1)
                cv2.rectangle(frame, (x0, bot), (x1, h), (30, 80, 180), -1)
                cv2.rectangle(frame, (x0 - 6, top - 22), (x1 + 6, top), (20, 60, 150), -1)
                cv2.rectangle(frame, (x0 - 6, bot), (x1 + 6, bot + 22), (20, 60, 150), -1)

            # Dibujo del ave
            parpadea = ahora < invul_hasta and int(ahora * 10) % 2 == 0
            if not parpadea:
                cv2.circle(frame, (bird_x, int(bird_y)), radio, (0, 215, 255), -1)
                cv2.circle(frame, (bird_x, int(bird_y)), radio, (0, 140, 200), 2)
                cv2.circle(frame, (bird_x + radio // 3, int(bird_y) - radio // 4), radio // 4, (255, 255, 255), -1)
                cv2.circle(frame, (bird_x + radio // 2, int(bird_y) - radio // 4), radio // 8, (0, 0, 0), -1)

            # HUD superior
            cv2.rectangle(frame, (0, 0), (w, 70), (10, 25, 50), -1)
            cv2.putText(frame, "FLAPPY SENAS | ESPOCH - TI", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            cv2.putText(frame, f"Nivel {nivel_i + 1}/{len(NIVELES_FLAPPY)}", (450, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            cv2.putText(frame, f"Puntos: {puntos}", (640, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 200), 2)
            cv2.putText(frame, f"Meta: {pasados}/{nv['meta']}", (860, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 220, 0), 2)

            for i in range(VIDAS_FLAPPY):
                color = (40, 40, 230) if i < vidas else (70, 70, 80)
                cv2.circle(frame, (w - 40 - i * 40, 35), 14, color, -1)

            cv2.putText(frame, "Indice = Altura | Pinza = Impulso hacia arriba | ESC = Salir",
                        (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

            if not mano_vista or (not mano and not en_pausa):
                cv2.putText(frame, "Coloca tu mano frente a la camara", (w // 2 - 280, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
            elif en_pausa:
                cv2.putText(frame, mensaje, (w // 2 - 140, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 220, 255), 4)

            cv2.imshow("SeñaVoz - Flappy Señas", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                return "salir", puntos
