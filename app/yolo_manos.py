"""
yolo_manos.py - Detector de manos híbrido: MediaPipe + YOLO como respaldo.

Idea: MediaPipe Hands sigue siendo quien da los 21 puntos de cada mano (el
reconocedor los necesita). YOLO solo busca la CAJA de la mano cuando MediaPipe
pierde una (movimiento rápido, manos superpuestas); esa caja se recorta y se
vuelve a pasar a MediaPipe, y los puntos se devuelven en coordenadas de la
imagen completa. Así detector_palabras.py recibe el mismo formato de siempre.

Requisitos (opcionales; si faltan, se usa solo MediaPipe y NO se cierra nada):
    pip install ultralytics
    un archivo de pesos YOLO de detección de MANOS, p. ej. ASSETS/modelos/manos.pt
    (los modelos YOLO estándar de COCO no tienen clase "mano").

Uso: detector = DetectorManosHibrido(max_num_hands=2, ...)
     resultados = detector.process(imagen_rgb)   # igual que mp Hands.process
"""

import time
from pathlib import Path
from types import SimpleNamespace

import mediapipe as mp

try:
    from mediapipe.framework.formats import landmark_pb2
except Exception:          # versiones sin esta ruta: se usa un objeto simple
    landmark_pb2 = None

RUTA_PESOS = Path(__file__).resolve().parent / "ASSETS" / "modelos" / "manos.pt"


def _lista_landmarks(puntos):
    """Crea una lista de landmarks compatible con draw_landmarks y el detector."""
    if landmark_pb2 is not None:
        return landmark_pb2.NormalizedLandmarkList(
            landmark=[landmark_pb2.NormalizedLandmark(x=x, y=y, z=z) for x, y, z in puntos])
    return SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in puntos])


class DetectorManosHibrido:

    def __init__(self, ruta_pesos=None, conf_yolo=0.35, margen=0.35, tam_yolo=320,
                 memoria=0.6, **config_mediapipe):
        manos = mp.solutions.hands
        self.max_manos = config_mediapipe.get("max_num_hands", 2)
        self._hands = manos.Hands(**config_mediapipe)
        self._hands_recorte = manos.Hands(static_image_mode=True, max_num_hands=1,
                                          model_complexity=1, min_detection_confidence=0.4)
        self.conf_yolo, self.margen, self.tam_yolo, self.memoria = conf_yolo, margen, tam_yolo, memoria
        self._esperadas = 0          # manos vistas hace poco (si hay menos ahora, se llama a YOLO)
        self._visto_en = 0.0
        self._yolo = self._cargar_yolo(Path(ruta_pesos) if ruta_pesos else RUTA_PESOS)
        self.yolo_activo = self._yolo is not None
        self.rescates = 0            # manos recuperadas con YOLO (para depurar)

    @staticmethod
    def _cargar_yolo(ruta):
        try:
            if not ruta.exists():
                print(f"[yolo_manos] sin pesos en {ruta}: se usa solo MediaPipe.")
                return None
            from ultralytics import YOLO
            return YOLO(str(ruta))
        except Exception as error:
            print(f"[yolo_manos] YOLO desactivado: {error!r}")
            return None

    def close(self):
        self._hands.close()
        self._hands_recorte.close()

    # ------------------------------------------------------------------
    @staticmethod
    def _centro(lista):
        pts = lista.landmark
        return sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts)

    def _cajas_yolo(self, imagen_rgb):
        res = self._yolo.predict(imagen_rgb, imgsz=self.tam_yolo, conf=self.conf_yolo,
                                 max_det=self.max_manos, verbose=False)[0]
        alto, ancho = imagen_rgb.shape[:2]
        cajas = []
        for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy():
            cajas.append((float(x1) / ancho, float(y1) / alto, float(x2) / ancho, float(y2) / alto))
        return cajas

    def _mano_en_caja(self, imagen_rgb, caja):
        """Recorta la caja (con margen), corre MediaPipe y devuelve (puntos, etiqueta)."""
        alto, ancho = imagen_rgb.shape[:2]
        x1, y1, x2, y2 = caja
        mx, my = (x2 - x1) * self.margen, (y2 - y1) * self.margen
        x1, y1 = max(0.0, x1 - mx), max(0.0, y1 - my)
        x2, y2 = min(1.0, x2 + mx), min(1.0, y2 + my)
        px1, py1, px2, py2 = int(x1 * ancho), int(y1 * alto), int(x2 * ancho), int(y2 * alto)
        if px2 - px1 < 20 or py2 - py1 < 20:
            return None
        r = self._hands_recorte.process(imagen_rgb[py1:py2, px1:px2])
        if not r.multi_hand_landmarks:
            return None
        cw, ch = (px2 - px1) / ancho, (py2 - py1) / alto
        puntos = [(x1 + p.x * cw, y1 + p.y * ch, p.z * cw)
                  for p in r.multi_hand_landmarks[0].landmark]
        return puntos, r.multi_handedness[0].classification[0].label

    # ------------------------------------------------------------------
    def process(self, imagen_rgb):
        ahora = time.time()
        r = self._hands.process(imagen_rgb)
        landmarks = list(r.multi_hand_landmarks or [])
        etiquetas = [h.classification[0].label for h in (r.multi_handedness or [])]

        if ahora - self._visto_en > self.memoria:
            self._esperadas = 0
        if len(landmarks) >= self._esperadas and landmarks:
            self._esperadas = len(landmarks)
        if landmarks:
            self._visto_en = ahora

        # YOLO solo trabaja cuando MediaPipe perdió una mano que acababa de ver
        if self._yolo is not None and len(landmarks) < min(self._esperadas, self.max_manos):
            try:
                centros = [self._centro(l) for l in landmarks]
                for caja in self._cajas_yolo(imagen_rgb):
                    if any(caja[0] <= cx <= caja[2] and caja[1] <= cy <= caja[3] for cx, cy in centros):
                        continue                      # esa mano ya la tiene MediaPipe
                    if len(landmarks) >= min(self._esperadas, self.max_manos):
                        break
                    rescatada = self._mano_en_caja(imagen_rgb, caja)
                    if rescatada:
                        puntos, etiqueta = rescatada
                        landmarks.append(_lista_landmarks(puntos))
                        etiquetas.append(etiqueta)
                        self.rescates += 1
            except Exception as error:                # un fallo de YOLO nunca cierra el programa
                print(f"[yolo_manos] error ignorado: {error!r}")
                self._yolo = None
                self.yolo_activo = False

        return SimpleNamespace(
            multi_hand_landmarks=landmarks or None,
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label=e)])
                              for e in etiquetas] or None)
