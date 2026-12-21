"""
manos_robustas.py - Capa de rescate sobre MediaPipe Hands.

Es un reemplazo directo: mismo .process(imagen_rgb) y mismo formato de salida
(multi_hand_landmarks / multi_handedness), más close() y uso con "with".

PRINCIPIO: lo que MediaPipe ya detecta bien pasa SIN TOCAR (mismas confianzas que pide
el programa, imagen completa, sin suavizado), porque los umbrales de detector_palabras.py
y clasificador.py están calibrados con esa salida. Esta capa solo actúa cuando MediaPipe
pierde una mano que acababa de ver, y todo lo que rescata se VALIDA antes de aceptarlo:

  1. Mano de lado / horizontal / palma arriba / boca abajo: se vuelve a buscar en un
     recorte alrededor de donde estaba, girado 90/180/270°, y los puntos se devuelven a
     la imagen original. Si no hay ninguna mano en pantalla, se busca en la imagen
     completa girada, pero una mano nueva solo se acepta si se confirma en 2 barridos
     seguidos, no está sobre una cara, tiene buena confianza y un esqueleto con
     proporciones de mano.
  2. Rescates: se exigen confianza alta, proporciones de mano y un tamaño parecido al de
     la mano que se perdió; así no aparecen manos falsas.
  3. Nunca se dibuja ni se entrega una mano "congelada": si no hay mano, no hay mano.
  4. Poca luz o poco contraste: mejora automática (CLAHE + gamma) solo cuando hace falta.
  5. Manos juntas / entrelazadas (p. ej. "amigo"): se descartan detecciones duplicadas y
     se mantiene la lateralidad de cada mano; si dos manos que estaban en contacto dejan
     de verse, resultados.estado.entrelazadas queda en True hasta 1.2 s (sin inventar
     puntos) para que el reconocedor lo use.

Todo se ajusta en AJUSTES (más abajo).
"""

import time
from collections import Counter, deque
from types import SimpleNamespace

import cv2
import numpy as np

try:
    import mediapipe as mp
except Exception:                      # permite importar el módulo sin mediapipe (pruebas)
    mp = None

try:
    from mediapipe.framework.formats import landmark_pb2
except Exception:                      # versiones sin esta ruta: objeto simple
    landmark_pb2 = None

AJUSTES = dict(
    # --- confianzas de MediaPipe: None = respetar lo que pide el programa (lo calibrado) ---
    deteccion_minima=None, seguimiento_minimo=None,
    deteccion_recorte=0.40,    # búsqueda en recortes (ya sabemos dónde buscar)
    deteccion_barrido=0.50,    # búsqueda en imagen completa girada
    # --- validación de lo que se rescata (evita manos falsas) ---
    puntaje_min_recorte=0.70,  # confianza mínima de la mano rescatada en un recorte
    puntaje_min_barrido=0.85,  # confianza mínima de una mano nueva hallada en el barrido
    barrido=True,              # buscar manos de lado cuando no hay ninguna en pantalla
    barrido_cada=3,            # cada cuántos fotogramas (cada barrido prueba los 3 giros)
    barrido_confirmaciones=2,  # barridos seguidos que deben coincidir
    barrido_dist=0.15,         # (en alturas de imagen) tolerancia de posición entre barridos
    filtrar_caras=True,        # un hallazgo del barrido sobre una cara se descarta
    ancho_barrido=640,         # el barrido se hace con la imagen reducida a este ancho
    max_llamadas_extra=4,      # máx. pasadas extra de MediaPipe por fotograma (solo al perder una mano)
    # --- memoria ---
    memoria_manos=0.6,         # s: una mano vista hace menos de esto se "espera" y se intenta recuperar
    retencion_contacto=1.2,    # s: cuánto dura estado.entrelazadas tras perderse dos manos juntas
    sep_contacto=1.8,          # distancia entre centros (en tamaños de palma) = manos en contacto
    duplicado=0.30,            # dos detecciones con puntos casi iguales (< 0.30 palmas) = la misma mano
    # --- opciones que NO se usan por defecto (alteraban el reconocimiento de palabras) ---
    suavizado_reposo=1.0,      # 1.0 = sin suavizado; menor = suaviza cuando la mano está quieta
    mov_rapido=0.03,
    fantasmas_en_salida=False,  # True = entrega la última postura de una mano perdida
    retencion=0.25,            # s (solo con fantasmas_en_salida)
    # --- imagen oscura / sin contraste ---
    usar_mejora=True, brillo_bajo=95, contraste_bajo=38,
)

# índices de MediaPipe
_PUNTOS_CENTRO = [0, 5, 9, 13, 17]
_ROTACIONES = (0, 1, 3, 2)         # k de np.rot90: 0°, 90° antihorario, 90° horario, 180°


# ----------------------------------------------------------------------
#  Utilidades de imagen / geometría
# ----------------------------------------------------------------------
def _mejorar(rgb):
    """Mejora contraste (CLAHE sobre la luminosidad) y aclara si sigue oscura."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    salida = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    if salida.mean() < 90:
        tabla = (255.0 * (np.arange(256) / 255.0) ** 0.7).astype(np.uint8)
        salida = cv2.LUT(salida, tabla)
    return salida


def _deshacer_rotacion(x, y, k):
    """(x, y) normalizados en la imagen girada con np.rot90(img, k) -> imagen original."""
    if k == 0:
        return x, y
    if k == 1:
        return 1.0 - y, x
    if k == 3:
        return y, 1.0 - x
    return 1.0 - x, 1.0 - y


def _lista_landmarks(puntos):
    """Lista de landmarks compatible con draw_landmarks y con detector_palabras."""
    if landmark_pb2 is not None:
        return landmark_pb2.NormalizedLandmarkList(
            landmark=[landmark_pb2.NormalizedLandmark(x=float(x), y=float(y), z=float(z))
                      for x, y, z in puntos])
    return SimpleNamespace(landmark=[SimpleNamespace(x=float(x), y=float(y), z=float(z))
                                     for x, y, z in puntos])


class _Det:
    """Una detección: 21 puntos normalizados + lateralidad + confianza."""
    __slots__ = ("pts", "etiqueta", "score", "centro", "tam", "centro_total", "rot")

    def __init__(self, pts, etiqueta, score, aspecto):
        self.pts, self.etiqueta, self.score = pts, etiqueta, score
        self.rot = 0                                          # giro con el que se encontró
        c = pts[_PUNTOS_CENTRO, :2].mean(axis=0)
        self.centro = np.array([c[0] * aspecto, c[1]])        # unidades: alto de imagen (palma)
        t = pts[:, :2].mean(axis=0)
        self.centro_total = np.array([t[0] * aspecto, t[1]])  # centro de los 21 puntos (para recortes)
        d = pts[9, :2] - pts[0, :2]
        self.tam = max(float(np.hypot(d[0] * aspecto, d[1])), 0.03)


class _Pista:
    """Una mano seguida en el tiempo (conserva identidad, lateralidad y velocidad)."""

    def __init__(self, ident, det, t):
        self.id = ident
        self.pts, self.centro, self.tam, self.score = det.pts.copy(), det.centro.copy(), det.tam, det.score
        self.centro_total = det.centro_total.copy()
        self.votos = deque([det.etiqueta], maxlen=9)
        self.t_real = t
        self.vel = np.zeros(2)
        self.real = True
        self.contacto = False
        self.pref = None            # variante (giro/mejora) que funcionó la última vez al rescatarla

    def prediccion(self, t):
        dt = t - self.t_real
        return self.centro + self.vel * min(dt, 0.3) if dt > 0.05 else self.centro

    def centro_busqueda(self, t):
        """Dónde centrar un recorte para volver a encontrar la mano completa."""
        return self.centro_total + (self.prediccion(t) - self.centro)

    @property
    def etiqueta(self):
        return Counter(self.votos).most_common(1)[0][0]


_DEDOS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def _plausible(pts, aspecto):
    """¿El esqueleto tiene proporciones de mano? Descarta basura (caras, fondo, esqueletos deformados)."""
    if not np.all(np.isfinite(pts)) or pts[:, 0].min() < -0.3 or pts[:, 0].max() > 1.3 \
            or pts[:, 1].min() < -0.3 or pts[:, 1].max() > 1.3:
        return False
    xy = pts[:, :2] * np.array([aspecto, 1.0])

    def dist(i, j):
        return float(np.linalg.norm(xy[i] - xy[j]))

    tam = dist(0, 9)
    if not 0.03 <= tam <= 0.6:
        return False
    if not 0.35 <= dist(5, 17) / tam <= 1.7:                 # ancho de la palma
        return False
    for d in _DEDOS:
        largo = dist(d[0], d[1]) + dist(d[1], d[2]) + dist(d[2], d[3])
        if not 0.45 <= largo / tam <= 2.0 or dist(d[0], d[3]) / largo < 0.15:
            return False
    return max(dist(0, d[3]) for d in _DEDOS) / tam <= 3.2   # alcance máximo de los dedos


def _caras_haar():
    """Buscador de caras de OpenCV (viene con opencv-python). Devuelve None si no está disponible."""
    try:
        clasificador = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if clasificador.empty():
            return None
    except Exception:
        return None

    def buscar(rgb):
        alto, ancho = rgb.shape[:2]
        f = 320.0 / ancho
        gris = cv2.cvtColor(cv2.resize(rgb, (320, max(1, int(alto * f)))), cv2.COLOR_RGB2GRAY)
        cajas = clasificador.detectMultiScale(gris, 1.2, 5, minSize=(30, 30))
        h, w = gris.shape
        return [(x / w, y / h, (x + cw) / w, (y + ch) / h) for x, y, cw, ch in cajas]
    return buscar


# ----------------------------------------------------------------------
class DetectorManosRobusto:

    def __init__(self, ajustes=None, fabrica_hands=None, buscar_caras=None, **config_mediapipe):
        self.aj = dict(AJUSTES)
        if ajustes:
            self.aj.update(ajustes)
        if fabrica_hands is None:
            if mp is None or not hasattr(mp, "solutions"):
                raise RuntimeError("mediapipe con mp.solutions.hands no está disponible")
            fabrica_hands = mp.solutions.hands.Hands
        a = self.aj
        self.max_manos = int(config_mediapipe.get("max_num_hands", 2))
        complejidad = config_mediapipe.get("model_complexity", 1)

        # Detección principal: EXACTAMENTE lo que pide el programa (lo calibrado con tus videos)
        principal = dict(config_mediapipe)
        principal["static_image_mode"] = False
        for clave, limite in (("min_detection_confidence", a["deteccion_minima"]),
                              ("min_tracking_confidence", a["seguimiento_minimo"])):
            if limite is not None and clave in principal:
                principal[clave] = min(principal[clave], limite)
        self._hands = fabrica_hands(**principal)
        # búsquedas "desde cero" (sin seguimiento): en recortes y en imagen completa girada
        self._hands_recorte = fabrica_hands(static_image_mode=True, max_num_hands=self.max_manos,
                                            model_complexity=complejidad,
                                            min_detection_confidence=a["deteccion_recorte"])
        self._hands_barrido = fabrica_hands(static_image_mode=True, max_num_hands=self.max_manos,
                                            model_complexity=complejidad,
                                            min_detection_confidence=a["deteccion_barrido"])
        self._buscar_caras = buscar_caras if buscar_caras is not None else (
            _caras_haar() if a["filtrar_caras"] else None)
        self.pistas = []
        self._siguiente = 0
        self._n = 0
        self._aspecto = 4 / 3
        self._oscuro_cache = (0, False)
        self._candidatos = []          # hallazgos del barrido pendientes de confirmar
        self._contacto = None          # (t, centro, tam) de la última vez que vimos dos manos juntas
        self.estado = SimpleNamespace(n_reales=0, n_fantasmas=0, juntas=False, entrelazadas=False)
        self.rescates = 0              # manos recuperadas con recortes/giros (para depurar)
        self.yolo_activo = False       # compatibilidad con yolo_manos.py

    # ------------------------------------------------------------------
    def close(self):
        for h in (self._hands, self._hands_recorte, self._hands_barrido):
            try:
                h.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def reiniciar(self):
        self.pistas, self._candidatos, self._contacto = [], [], None

    # ------------------------------------------------------------------
    #  Imagen
    # ------------------------------------------------------------------
    def _reducir(self, rgb):
        ancho = rgb.shape[1]
        objetivo = self.aj["ancho_barrido"]
        if ancho <= objetivo:
            return rgb
        return cv2.resize(rgb, (objetivo, int(rgb.shape[0] * objetivo / ancho)), interpolation=cv2.INTER_AREA)

    def _oscuro(self, rgb):
        """¿Imagen oscura o sin contraste? Se revisa cada 8 fotogramas."""
        if self._n % 8 == 1 or self._oscuro_cache[0] == 0:
            mini = cv2.cvtColor(cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            self._oscuro_cache = (self._n, bool(mini.mean() < self.aj["brillo_bajo"]
                                                or mini.std() < self.aj["contraste_bajo"]))
        return self._oscuro_cache[1]

    # ------------------------------------------------------------------
    #  Detección
    # ------------------------------------------------------------------
    def _extraer(self, res, region=None, rot=0):
        """Convierte un resultado de MediaPipe en _Det en coordenadas de la imagen completa."""
        dets = []
        if not res or not res.multi_hand_landmarks:
            return dets
        etiquetas = res.multi_handedness or []
        for i, lista in enumerate(res.multi_hand_landmarks):
            pts = np.array([(p.x, p.y, p.z) for p in lista.landmark], dtype=float)
            etiqueta, score = "Right", 0.5
            if i < len(etiquetas):
                clase = etiquetas[i].classification[0]
                etiqueta, score = clase.label, float(getattr(clase, "score", 0.5))
            if rot or region is not None:
                x, y = _deshacer_rotacion(pts[:, 0], pts[:, 1], rot)
                if region is not None:
                    x0, y0, cw, ch, ancho, alto = region
                    pts = np.stack([(x0 + x * cw) / ancho, (y0 + y * ch) / alto, pts[:, 2] * cw / ancho], axis=1)
                else:
                    pts = np.stack([x, y, pts[:, 2]], axis=1)
            det = _Det(pts, etiqueta, score, self._aspecto)
            det.rot = rot
            dets.append(det)
        return dets

    def _pasar(self, motor, imagen, rot=0, mejorar=False, region_px=None):
        """Una pasada de MediaPipe sobre (una región de) la imagen, con giro opcional."""
        alto, ancho = imagen.shape[:2]
        x0, y0, cw, ch = (0, 0, ancho, alto) if region_px is None else region_px
        recorte = imagen[y0:y0 + ch, x0:x0 + cw]
        if min(cw, ch) < 256:                                   # zoom a manos pequeñas
            f = 256.0 / min(cw, ch)
            recorte = cv2.resize(recorte, (int(cw * f), int(ch * f)), interpolation=cv2.INTER_CUBIC)
        if mejorar:
            recorte = _mejorar(recorte)
        entrada = np.ascontiguousarray(np.rot90(recorte, rot))
        return self._extraer(motor.process(entrada), (x0, y0, cw, ch, ancho, alto), rot)

    def _sin_duplicados(self, dets):
        """Quita detecciones que son la misma mano (puntos casi idénticos); se queda la de más confianza."""
        mantener = []
        for d in sorted(dets, key=lambda d: -d.score):
            igual = False
            for k in mantener:
                dif = (d.pts[:, :2] - k.pts[:, :2]) * np.array([self._aspecto, 1.0])
                if np.linalg.norm(dif, axis=1).mean() < self.aj["duplicado"] * (d.tam + k.tam) / 2:
                    igual = True
                    break
            if not igual:
                mantener.append(d)
        return mantener[:self.max_manos]

    def _variantes(self, mejorar):
        v = [(k, mejorar) for k in _ROTACIONES]
        if self.aj["usar_mejora"]:
            v.append((0, not mejorar))
        return v

    def _emparejar(self, dets, t):
        """Asigna cada detección a la mano seguida más cercana. -> ({idx_pista: idx_det}, {det sin pista})"""
        cand = sorted((float(np.linalg.norm(d.centro - p.prediccion(t))), i, j)
                      for i, d in enumerate(dets) for j, p in enumerate(self.pistas))
        asign, usados = {}, set()
        for dist, i, j in cand:
            p = self.pistas[j]
            if j in asign or i in usados:
                continue
            if dist > max(0.30, 1.2 * p.tam) + 0.8 * min(t - p.t_real, 1.0):
                continue
            asign[j] = i
            usados.add(i)
        return asign, set(range(len(dets))) - usados

    # ------------------------------------------------------------------
    #  Rescate de manos perdidas (todo se valida)
    # ------------------------------------------------------------------
    def _valida_rescate(self, d, p):
        """Una mano rescatada debe parecerse a la que se perdió y a una mano de verdad."""
        return (d.score >= self.aj["puntaje_min_recorte"] and 0.6 <= d.tam / p.tam <= 1.6
                and _plausible(d.pts, self._aspecto))

    def _recuperar(self, imagen, dets, t, mejorar):
        """Busca de nuevo las manos recién perdidas: recorte + zoom + giros."""
        a, asp = self.aj, self._aspecto
        alto, ancho = imagen.shape[:2]
        asign, _ = self._emparejar(dets, t)
        faltan = sorted((p for j, p in enumerate(self.pistas)
                         if j not in asign and t - p.t_real <= a["memoria_manos"]),
                        key=lambda p: -p.t_real)
        variantes = self._variantes(mejorar)
        base = (self._n * 2) % len(variantes)
        nuevos, llamadas = [], 0

        def region(centro, lado_h):
            lado = int(max(64, min(lado_h * alto, alto, ancho)))
            cx, cy = centro[0] / asp * ancho, centro[1] * alto
            x0 = int(np.clip(cx - lado / 2, 0, ancho - lado))
            y0 = int(np.clip(cy - lado / 2, 0, alto - lado))
            return (x0, y0, lado, lado)

        # 1) dos manos que estaban juntas y se perdieron: un recorte que abarque a ambas
        juntas = [p for p in faltan if p.contacto]
        if len(juntas) >= 2:
            p1, p2 = juntas[0], juntas[1]
            c1, c2 = p1.centro_busqueda(t), p2.centro_busqueda(t)
            lado_h = max(0.45, float(np.linalg.norm(c1 - c2)) + 3.6 * (p1.tam + p2.tam) / 2)
            idx0 = p1.pref if p1.pref is not None and p1.pref < len(variantes) else base
            k, m = variantes[idx0]
            for d in self._pasar(self._hands_recorte, imagen, k, m, region((c1 + c2) / 2, lado_h)):
                if any(self._valida_rescate(d, p) for p in (p1, p2)):
                    nuevos.append(d)
            llamadas += 1

        # 2) cada mano perdida: recorte alrededor de donde debería estar
        for p in faltan[:2]:
            if any(self._valida_rescate(d, p) and np.linalg.norm(d.centro - p.prediccion(t)) < 2.0 * p.tam
                   for d in nuevos):
                continue
            ciclo = [(base + i) % len(variantes) for i in range(len(variantes))]
            if p.pref is not None and p.pref < len(variantes):      # primero lo que funcionó la vez anterior
                ciclo = [p.pref] + [i for i in ciclo if i != p.pref]
            for idx in ciclo[:2]:
                if llamadas >= a["max_llamadas_extra"]:
                    break
                k, m = variantes[idx]
                encontrados = self._pasar(self._hands_recorte, imagen, k, m,
                                          region(p.centro_busqueda(t), max(3.6 * p.tam, 0.30)))
                llamadas += 1
                validos = [d for d in encontrados if self._valida_rescate(d, p)
                           and np.linalg.norm(d.centro - p.prediccion(t)) < 2.0 * p.tam]
                nuevos += validos
                if validos:
                    p.pref = idx
                    break

        if nuevos:
            antes = len(dets)
            dets = self._sin_duplicados(dets + nuevos)
            self.rescates += max(0, len(dets) - antes)
        return dets

    def _en_cara(self, d, caras):
        x, y = d.centro[0] / self._aspecto, d.centro[1]
        for x1, y1, x2, y2 in caras:
            mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
            if x1 - mx <= x <= x2 + mx and y1 - my <= y <= y2 + my:
                return True
        return False

    def _barrer(self, imagen):
        """Sin ninguna mano visible: busca en la imagen completa girada (mano de lado / boca abajo).
        Una mano nueva solo se acepta si pasa todos los filtros y se confirma en barridos seguidos."""
        a = self.aj
        peq = self._reducir(imagen)
        brutas = []
        for rot in (1, 3, 2):
            brutas += self._pasar(self._hands_barrido, peq, rot)
        dets = [d for d in self._sin_duplicados(brutas)
                if d.score >= a["puntaje_min_barrido"] and 0.03 <= d.tam <= 0.6 and _plausible(d.pts, self._aspecto)]
        if dets and self._buscar_caras is not None:
            try:
                caras = self._buscar_caras(peq) or []
            except Exception:
                caras = []
            dets = [d for d in dets if not self._en_cara(d, caras)]

        vigentes = [c for c in self._candidatos if self._n - c["n"] <= 2 * a["barrido_cada"] + 1]
        aceptadas = []
        for d in dets:
            cerca = [c for c in vigentes if np.linalg.norm(c["centro"] - d.centro) <= a["barrido_dist"]]
            if cerca:
                c = min(cerca, key=lambda c: np.linalg.norm(c["centro"] - d.centro))
                c["hits"] += 1
                c["centro"], c["n"] = d.centro, self._n
            else:
                c = dict(centro=d.centro, hits=1, n=self._n)
                vigentes.append(c)
            if c["hits"] >= a["barrido_confirmaciones"]:
                aceptadas.append(d)
        self._candidatos = vigentes
        if aceptadas:
            self.rescates += len(aceptadas)
        return aceptadas

    # ------------------------------------------------------------------
    #  Seguimiento
    # ------------------------------------------------------------------
    def _fusionar(self, p, d, t):
        """Actualiza una mano seguida con su nueva detección (suavizado opcional, apagado por defecto)."""
        a = self.aj
        dt = max(t - p.t_real, 1e-3)
        mov = float(np.linalg.norm(d.centro - p.centro))
        if a["suavizado_reposo"] >= 1.0 or dt > 0.12:
            alfa = 1.0
        else:
            alfa = a["suavizado_reposo"] + (1.0 - a["suavizado_reposo"]) * min(1.0, mov / a["mov_rapido"])
        pts = d.pts if alfa >= 1.0 else p.pts + alfa * (d.pts - p.pts)
        p.vel = 0.6 * p.vel + 0.4 * ((d.centro - p.centro) / dt)
        p.pts = pts
        p.centro = np.array([pts[_PUNTOS_CENTRO, 0].mean() * self._aspecto, pts[_PUNTOS_CENTRO, 1].mean()])
        dd = pts[9, :2] - pts[0, :2]
        p.tam = max(float(np.hypot(dd[0] * self._aspecto, dd[1])), 0.03)
        p.centro_total = np.array([pts[:, 0].mean() * self._aspecto, pts[:, 1].mean()])
        p.score, p.t_real, p.real = d.score, t, True
        p.votos.append(d.etiqueta)

    def _actualizar(self, dets, t):
        a = self.aj
        for p in self.pistas:
            p.real = False
        asign, sobran = self._emparejar(dets, t)
        for j, i in asign.items():
            self._fusionar(self.pistas[j], dets[i], t)
        for i in sorted(sobran):
            if len(self.pistas) < self.max_manos + 2:
                nueva = _Pista(self._siguiente, dets[i], t)
                nueva.pref = _ROTACIONES.index(dets[i].rot) if dets[i].rot else None   # recordar el giro que funcionó
                self.pistas.append(nueva)
                self._siguiente += 1

        def limite(p):
            extra = (a["retencion_contacto"] if p.contacto else a["retencion"]) if a["fantasmas_en_salida"] else 0.0
            return max(a["memoria_manos"], extra)
        self.pistas = [p for p in self.pistas if t - p.t_real <= limite(p)]

        reales = [p for p in self.pistas if p.real]
        for p in reales:            # contacto: solo se recalcula en las manos vistas este fotograma
            p.contacto = any(o is not p and np.linalg.norm(p.centro - o.centro)
                             <= a["sep_contacto"] * (p.tam + o.tam) / 2 for o in self.pistas)
        juntas = len(reales) >= 2 and any(
            np.linalg.norm(x.centro - y.centro) <= a["sep_contacto"] * (x.tam + y.tam) / 2
            for i, x in enumerate(reales) for y in reales[i + 1:])
        if juntas:
            self._contacto = (t, np.mean([p.centro for p in reales], axis=0), float(np.mean([p.tam for p in reales])))

        # Manos entrelazadas / plegaria: dos manos que estaban juntas y ya no se ven las dos.
        # Es solo una señal: NO se inventan puntos de la mano.
        entrelazadas = False
        if self._contacto is not None and len(reales) < 2:
            t0, c0, tam0 = self._contacto
            entrelazadas = (t - t0 <= a["retencion_contacto"]
                            and all(np.linalg.norm(p.centro - c0) <= 2.0 * tam0 for p in reales))

        salida = [p for p in self.pistas
                  if p.real or (a["fantasmas_en_salida"]
                                and t - p.t_real <= (a["retencion_contacto"] if p.contacto else a["retencion"]))]
        salida = sorted(sorted(salida, key=lambda p: (not p.real, p.id))[:self.max_manos], key=lambda p: p.id)
        listas, etiquetas = [], []
        for p in salida:
            listas.append(_lista_landmarks(p.pts))
            etiquetas.append(SimpleNamespace(classification=[SimpleNamespace(label=p.etiqueta, score=p.score)]))

        self.estado = SimpleNamespace(n_reales=len(reales), n_fantasmas=len(salida) - len([p for p in salida if p.real]),
                                      juntas=juntas, entrelazadas=bool(entrelazadas))
        return SimpleNamespace(multi_hand_landmarks=listas or None,
                               multi_handedness=etiquetas or None,
                               estado=self.estado)

    # ------------------------------------------------------------------
    def process(self, imagen_rgb, ahora=None):
        t = time.time() if ahora is None else ahora
        alto, ancho = imagen_rgb.shape[:2]
        self._aspecto = ancho / alto
        self._n += 1
        try:
            mejorar = bool(self.aj["usar_mejora"] and self._oscuro(imagen_rgb))
            entrada = _mejorar(imagen_rgb) if mejorar else imagen_rgb
            dets = self._sin_duplicados(self._extraer(self._hands.process(entrada)))
            esperadas = min(self.max_manos, sum(1 for p in self.pistas
                                                if t - p.t_real <= self.aj["memoria_manos"]))
            if len(dets) < esperadas:
                dets = self._recuperar(imagen_rgb, dets, t, mejorar)
            elif (not dets and esperadas == 0 and self.aj["barrido"]
                  and self._n % self.aj["barrido_cada"] == 0):
                dets = self._barrer(imagen_rgb)
            return self._actualizar(dets, t)
        except Exception as error:      # un fallo de detección nunca debe cerrar el programa
            print(f"[manos_robustas] error ignorado: {error!r}")
            return self._actualizar([], t)
