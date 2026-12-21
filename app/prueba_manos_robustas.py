"""
Pruebas de manos_robustas.py SIN cámara ni MediaPipe real.

Se usa un "MediaPipe falso" con la misma debilidad que el real: solo detecta manos
derechas (dedos hacia arriba). Las manos se dibujan como óvalos orientados cuyo brillo
sube hacia las puntas de los dedos. Así se comprueba que los giros, los recortes y la
conversión de coordenadas devuelven los puntos en su sitio correcto.

Uso:  python prueba_manos_robustas.py
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manos_robustas import DetectorManosRobusto, _deshacer_rotacion, _mejorar

W, H = 640, 360
FPS = 30
SIN_MEJORA = {"usar_mejora": False}
resultados_pruebas = []


# ----------------------------------------------------------------------
#  Mundo falso
# ----------------------------------------------------------------------
def escena(manos):
    """manos: lista de (cx, cy, ang_grados, largo, ancho). ang: 0=dedos a la derecha, -90=arriba."""
    img = np.full((H, W, 3), 40, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    for cx, cy, ang, largo, ancho in manos:
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        u = ((xx - cx) * c + (yy - cy) * s) / (largo / 2)
        v = (-(xx - cx) * s + (yy - cy) * c) / (ancho / 2)
        dentro = u ** 2 + v ** 2 <= 1
        img[dentro] = (200 + 55 * (u[dentro] + 1) / 2).astype(np.uint8)[:, None]
    return img


def verdad(cx, cy, ang, largo):
    """(muñeca, nudillo medio) reales en píxeles."""
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    m = (cx - c * largo / 2, cy - s * largo / 2)
    return m, (m[0] + 0.4 * largo * c, m[1] + 0.4 * largo * s)


class ManosFalsas:
    """Detecta solo óvalos con los dedos hacia arriba (como la debilidad real de MediaPipe)."""
    llamadas = 0
    duplicar = False
    etiqueta = "Right"
    falla = False
    puntaje = 0.9
    forma_rara = False
    kw_principal = None

    def __init__(self, **kw):
        self.estatico = kw.get("static_image_mode", False)
        if not self.estatico:
            ManosFalsas.kw_principal = kw

    def close(self):
        pass

    @staticmethod
    def _esq(cx, ybot, largo, ancho, alto):
        pts = []
        desv = (-.6, -.2, .2, .6)
        for i in range(21):
            if i == 0:
                s, off = 0.0, 0.0
            elif i <= 4:                                    # pulgar
                s, off = 0.1 + 0.3 * (i - 1) / 3, -(0.9 + 0.1 * (i - 1)) * largo * .25
            else:
                k, j = (i - 5) // 4, (i - 5) % 4
                s = 0.4 + (0.05 if ManosFalsas.forma_rara else 0.6) * j / 3
                off = desv[k] * largo * .25
            pts.append(SimpleNamespace(x=(cx + off) / ancho, y=(ybot - s * largo) / alto, z=0.0))
        return pts

    def process(self, img):
        ManosFalsas.llamadas += 1
        if ManosFalsas.falla:
            raise RuntimeError("fallo simulado")
        alto, ancho = img.shape[:2]
        gris = img.mean(axis=2)
        mascara = (gris > 150).astype(np.uint8)
        n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mascara)
        manos = []
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < 300:
                continue
            ys, xs = np.nonzero(etiquetas == k)
            pesos = gris[ys, xs] - 150
            dx, dy = (xs * pesos).sum() / pesos.sum() - xs.mean(), (ys * pesos).sum() / pesos.sum() - ys.mean()
            if not (dy < 0 and abs(dy) > 2 * abs(dx)):          # solo "dedos hacia arriba"
                continue
            largo = ys.max() - ys.min()
            pts = ManosFalsas._esq(xs.mean(), ys.max(), largo, ancho, alto)
            manos.append(pts)
            if ManosFalsas.duplicar:
                manos.append([SimpleNamespace(x=p.x + 0.002, y=p.y, z=0.0) for p in pts])
        if not manos:
            return SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)
        return SimpleNamespace(
            multi_hand_landmarks=[SimpleNamespace(landmark=m) for m in manos],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label=ManosFalsas.etiqueta,
                                                                              score=ManosFalsas.puntaje)])
                              for _ in manos])


def nuevo(max_manos=2, caras=None, **aj):
    ManosFalsas.llamadas, ManosFalsas.duplicar, ManosFalsas.etiqueta, ManosFalsas.falla = 0, False, "Right", False
    ManosFalsas.puntaje, ManosFalsas.forma_rara = 0.9, False
    ajustes = dict(SIN_MEJORA)
    ajustes.update(aj)
    return DetectorManosRobusto(ajustes=ajustes, fabrica_hands=ManosFalsas, max_num_hands=max_manos,
                                buscar_caras=(lambda img: caras or []),
                                model_complexity=1, min_detection_confidence=0.6, min_tracking_confidence=0.5)


def punto_px(res, i=0, idx=0):
    p = res.multi_hand_landmarks[i].landmark[idx]
    return p.x * W, p.y * H


def nudillos(res, i=0):
    """Promedio de los 4 nudillos (5, 9, 13, 17): punto del eje de la mano a 0.4 del largo."""
    pts = res.multi_hand_landmarks[i].landmark
    return (np.mean([pts[k].x for k in (5, 9, 13, 17)]) * W, np.mean([pts[k].y for k in (5, 9, 13, 17)]) * H)


def comprobar(nombre, ok, detalle=""):
    resultados_pruebas.append(bool(ok))
    print(f"{'OK   ' if ok else 'FALLA'} {nombre}  {detalle}")


# ----------------------------------------------------------------------
vacia = escena([])
HOLA_ESC = escena([(320, 180, -90, 200, 90)])


def err_pos(res, ang, cx=320, cy=180, largo=200):
    m, n9 = verdad(cx, cy, ang, largo)
    mx, my = punto_px(res, 0, 0)
    nx, ny = nudillos(res)
    return max(abs(mx - m[0]), abs(my - m[1]), abs(nx - n9[0]), abs(ny - n9[1]))


print("=== Giros: la conversión de coordenadas es exacta ===")
ok = True
for k in (1, 2, 3):
    img = np.zeros((40, 70), np.uint8)
    r, c = 11, 53
    img[r, c] = 255
    rot = np.rot90(img, k)
    rr, cc = np.argwhere(rot == 255)[0]
    x, y = _deshacer_rotacion((cc + .5) / rot.shape[1], (rr + .5) / rot.shape[0], k)
    ok &= abs(x - (c + .5) / 70) < 1e-9 and abs(y - (r + .5) / 40) < 1e-9
comprobar("np.rot90 k=1,2,3 se deshace correctamente", ok)

print("\n=== Lo que MediaPipe ya detecta pasa SIN TOCAR (para no romper HOLA / NO / SÍ) ===")
d = nuevo()
res = d.process(HOLA_ESC, ahora=0.0)
comprobar("mano normal: ubicada bien", res.multi_hand_landmarks and err_pos(res, -90) < 3)
crudo = ManosFalsas(static_image_mode=True).process(HOLA_ESC)
a = np.array([(p.x, p.y, p.z) for p in crudo.multi_hand_landmarks[0].landmark])
b = np.array([(p.x, p.y, p.z) for p in res.multi_hand_landmarks[0].landmark])
comprobar("los 21 puntos salen idénticos a los de MediaPipe (sin suavizar ni mover)", np.abs(a - b).max() < 1e-5,
          f"(diferencia máx {np.abs(a - b).max():.1e})")
comprobar("respeta las confianzas que pide el programa (0.6 / 0.5, sin bajarlas)",
          ManosFalsas.kw_principal["min_detection_confidence"] == 0.6
          and ManosFalsas.kw_principal["min_tracking_confidence"] == 0.5
          and ManosFalsas.kw_principal["static_image_mode"] is False)
llam = ManosFalsas.llamadas
d.process(HOLA_ESC, ahora=1 / FPS)
comprobar("con la mano bien detectada no hace pasadas extra", ManosFalsas.llamadas - llam == 1)

print("\n=== Mano horizontal desde cero (barrido girado, confirmado en 2 barridos) ===")
for ang, nombre in ((0, "dedos a la derecha"), (180, "dedos a la izquierda"), (90, "dedos hacia abajo")):
    d = nuevo()
    salidas = [d.process(escena([(320, 180, ang, 200, 90)]), ahora=i / FPS) for i in range(20)]
    primera = next((i for i, r in enumerate(salidas) if r.multi_hand_landmarks), None)
    e = err_pos(salidas[-1], ang) if salidas[-1].multi_hand_landmarks else 999
    huecos = sum(r.multi_hand_landmarks is None for r in salidas[primera:]) if primera is not None else 99
    comprobar(f"mano {nombre}", primera is not None and primera >= 3 and e < 4 and huecos == 0,
              f"(aceptada en el fotograma {primera}, error {e:.1f}px, huecos después: {huecos})")

print("\n=== Manos FALSAS: no se aceptan ===")
for nombre, cfg in (("confianza baja (0.5)", dict(puntaje=0.5)), ("esqueleto sin forma de mano", dict(forma_rara=True))):
    d = nuevo()
    for k, v in cfg.items():
        setattr(ManosFalsas, k, v)
    vistas = sum(d.process(escena([(320, 180, 0, 200, 90)]), ahora=i / FPS).multi_hand_landmarks is not None
                 for i in range(40))
    comprobar(f"barrido: {nombre}", vistas == 0, f"(aceptada {vistas} veces)")

d = nuevo()
vistas = [d.process(escena([(320, 180, 0, 200, 90)]) if i < 3 else vacia, ahora=i / FPS).multi_hand_landmarks is not None
          for i in range(30)]
comprobar("barrido: un destello de un solo barrido no se acepta", not any(vistas))

cara = [(0.30, 0.10, 0.70, 0.90)]                          # caja de cara que cubre el centro de la imagen
d = nuevo(caras=cara)
vistas = sum(d.process(escena([(320, 180, 0, 200, 90)]), ahora=i / FPS).multi_hand_landmarks is not None
             for i in range(30))
d2 = nuevo()
vistas2 = sum(d2.process(escena([(320, 180, 0, 200, 90)]), ahora=i / FPS).multi_hand_landmarks is not None
              for i in range(30))
comprobar("barrido: algo sobre una cara se descarta (y sin cara sí se acepta)", vistas == 0 and vistas2 > 0,
          f"(con cara {vistas}, sin cara {vistas2})")

print("\n=== La mano se gira en pleno movimiento (se pierde y se recupera) ===")
d = nuevo()
for i in range(10):
    d.process(HOLA_ESC, ahora=i / FPS)
max_extra, encontrada, huecos = 0, None, 0
for j in range(10):
    antes = ManosFalsas.llamadas
    res = d.process(escena([(320 + 4 * j, 180, 0, 200, 90)]), ahora=(10 + j) / FPS)
    max_extra = max(max_extra, ManosFalsas.llamadas - antes - 1)
    huecos += res.multi_hand_landmarks is None
    if res.multi_hand_landmarks and encontrada is None:
        encontrada = j
e = err_pos(res, 0, cx=320 + 36)
comprobar("recupera la mano girada en 1-2 fotogramas y bien ubicada", encontrada is not None and encontrada <= 2 and e < 5,
          f"(recuperada en el fotograma {encontrada}, error {e:.1f}px)")
comprobar("pasadas extra limitadas por fotograma", max_extra <= d.aj["max_llamadas_extra"], f"(máx {max_extra})")

d = nuevo()
for i in range(10):
    d.process(HOLA_ESC, ahora=i / FPS)
ManosFalsas.puntaje = 0.5
vistas = sum(d.process(escena([(320 + 4 * j, 180, 0, 200, 90)]), ahora=(10 + j) / FPS).multi_hand_landmarks is not None
             for j in range(10))
comprobar("un rescate de baja confianza no se acepta", vistas == 0, f"(aceptado {vistas} veces)")

print("\n=== Nunca queda una mano 'congelada' en pantalla ===")
d = nuevo()
for i in range(10):
    d.process(HOLA_ESC, ahora=i / FPS)
res = d.process(vacia, ahora=10 / FPS)
comprobar("al irse la mano, en el mismo fotograma ya no hay mano", res.multi_hand_landmarks is None)
res = d.process(escena([(500, 100, -90, 200, 90)]), ahora=11 / FPS)
comprobar("al aparecer en otro sitio se ve donde está (no donde estaba)", err_pos(res, -90, cx=500, cy=100) < 3)

print("\n=== Manos juntas que dejan de verse (plegaria / entrelazadas) ===")
d = nuevo()
juntas = escena([(270, 180, -90, 200, 90), (380, 180, -90, 200, 90)])
for i in range(15):
    res = d.process(juntas, ahora=i / FPS)
comprobar("ve las dos manos juntas", len(res.multi_hand_landmarks or []) == 2 and d.estado.juntas
          and not d.estado.entrelazadas)
res = d.process(vacia, ahora=15 / FPS)
comprobar("al perderse: sin manos inventadas, pero estado.entrelazadas = True",
          res.multi_hand_landmarks is None and d.estado.entrelazadas)
res = d.process(vacia, ahora=(15 + 30) / FPS)
comprobar("la señal dura hasta ~1.2 s", d.estado.entrelazadas)
res = d.process(vacia, ahora=(15 + 40) / FPS)
comprobar("luego se apaga", not d.estado.entrelazadas)
d2 = nuevo()
for i in range(15):
    d2.process(juntas, ahora=i / FPS)
res = d2.process(escena([(570, 180, -90, 200, 90)]), ahora=16 / FPS)
comprobar("si una mano reaparece lejos, no hay 'entrelazadas'", not d2.estado.entrelazadas and len(res.multi_hand_landmarks) == 1)
d3 = nuevo()
lejos = escena([(100, 180, -90, 200, 90), (560, 180, -90, 200, 90)])
for i in range(15):
    d3.process(lejos, ahora=i / FPS)
d3.process(vacia, ahora=15 / FPS)
comprobar("manos separadas que se pierden no cuentan como entrelazadas", not d3.estado.entrelazadas)

print("\n=== Duplicados, lateralidad y errores ===")
d = nuevo()
ManosFalsas.duplicar = True
res = d.process(HOLA_ESC, ahora=0.0)
comprobar("una sola mano detectada dos veces = una mano", len(res.multi_hand_landmarks) == 1)

d = nuevo()
for i in range(8):
    d.process(HOLA_ESC, ahora=i / FPS)
ManosFalsas.etiqueta = "Left"
res = d.process(HOLA_ESC, ahora=8 / FPS)
comprobar("una lateralidad errónea suelta no cambia la etiqueta", res.multi_handedness[0].classification[0].label == "Right")

oscura = (np.random.default_rng(1).integers(5, 40, (H, W, 3))).astype(np.uint8)
mej = _mejorar(oscura)
comprobar("la mejora aclara imágenes oscuras", mej.mean() > oscura.mean() + 15 and mej.shape == oscura.shape,
          f"(brillo {oscura.mean():.0f} -> {mej.mean():.0f})")

d = nuevo()
d.process(HOLA_ESC, ahora=0.0)
ManosFalsas.falla = True
try:
    d.process(HOLA_ESC, ahora=1 / FPS)
    comprobar("un error interno no tumba el programa", True)
except Exception as e:
    comprobar("un error interno no tumba el programa", False, repr(e))

# ----------------------------------------------------------------------
print("\n=== HOLA / NO / SÍ: el reconocedor da lo mismo con y sin esta capa ===")
sys.path.insert(0, "/mnt/user-data/uploads")
from detector_palabras import DetectorDinamicoLSEC

BASE = {"i": (-0.38, -0.95), "m": (0.0, -1.0), "a": (0.36, -0.95), "q": (0.70, -0.82)}
IDX = {"i": (5, 6, 7, 8), "m": (9, 10, 11, 12), "a": (13, 14, 15, 16), "q": (17, 18, 19, 20)}
PULGAR = {"abierto": (-1.3, -0.5), "cerrado": (0.0, -0.2)}


def mano_sint(ext="", pulgar="cerrado", angulo=0, apertura=0.0, centro=(500, 300)):
    p = [(0.0, 0.0)] * 21
    p[1], p[2], p[3], p[4] = (-0.4, -0.2), (-0.55, -0.45), (-0.7, -0.65), PULGAR[pulgar]
    for dd, (bx, by) in BASE.items():
        a_, b_, c_, e_ = IDX[dd]
        desv = apertura * {"i": -1, "m": 0, "a": 1, "q": 1.5}[dd]
        p[a_] = (bx, by)
        if dd in ext:
            p[b_], p[c_], p[e_] = (bx + desv * .3, by - .35), (bx + desv * .6, by - .65), (bx + desv, by - .95)
        else:
            p[b_], p[c_], p[e_] = (bx, by - .25), (bx, by - .05), (bx, by + .30)
    r = math.radians(angulo)
    cs, sn = math.cos(r), math.sin(r)
    return [((centro[0] + (cs * x - sn * y) * 100) / 1000, (centro[1] + (sn * x + cs * y) * 100) / 1000, 0.0) for x, y in p]


def gesto_hola():
    seq = []
    for dur, cerrada in ((0.35, False), (0.30, True), (0.30, False), (0.30, True), (0.9, False)):
        seq += [mano_sint("" if cerrada else "imaq", "cerrado" if cerrada else "abierto")] * int(dur * FPS)
    return seq


def gesto_no():
    return [mano_sint("im", "abierto", apertura=0.55 * (0.5 + 0.5 * math.sin(2 * math.pi * (k / FPS) / 0.7)))
            for k in range(int(2.2 * FPS))]


def gesto_si():
    return [mano_sint("", angulo=-90 + 17 * math.sin(2 * math.pi * (k / FPS) / 0.6)) for k in range(int(2.0 * FPS))]


class Guion:
    """MediaPipe falso que repite una secuencia de puntos ya preparada (None = no ve la mano)."""
    secuencia, pos = [], 0

    def __init__(self, **kw):
        self.estatico = kw.get("static_image_mode", False)

    def close(self):
        pass

    def process(self, img):
        if self.estatico:
            return SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)
        f = Guion.secuencia[Guion.pos]
        Guion.pos += 1
        if f is None:
            return SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)
        return SimpleNamespace(
            multi_hand_landmarks=[SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in f])],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Right", score=0.95)])])


def palabras(secuencia, con_capa):
    reco = DetectorDinamicoLSEC(aspecto=4 / 3)
    Guion.secuencia, Guion.pos = secuencia, 0
    capa = DetectorManosRobusto(ajustes=SIN_MEJORA, fabrica_hands=Guion, buscar_caras=lambda i: [],
                                max_num_hands=2, model_complexity=1,
                                min_detection_confidence=0.6, min_tracking_confidence=0.5) if con_capa else None
    img = np.zeros((480, 640, 3), np.uint8)
    hallazgos = []
    for i in range(len(secuencia)):
        if capa:
            r = capa.process(img, ahora=i / FPS)
            marcos, lat = r.multi_hand_landmarks, [h.classification[0].label for h in r.multi_handedness or []]
        else:
            f = secuencia[i]
            marcos = None if f is None else [SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in f])]
            lat = ["Right"] if f else []
        n = reco.procesar(marcos, lat, ahora=i / FPS)[0]
        if n:
            hallazgos.append(n)
    return hallazgos


for nombre, gen, esperada in (("HOLA", gesto_hola, "HOLA"), ("NO", gesto_no, "NO"), ("SÍ", gesto_si, "SÍ")):
    sec = gen()
    sec_hueco = list(sec)
    for k in range(14, 17):                     # MediaPipe pierde la mano 3 fotogramas a mitad de la seña
        sec_hueco[k] = None
    directo, con = palabras(sec, False), palabras(sec, True)
    directo_h, con_h = palabras(sec_hueco, False), palabras(sec_hueco, True)
    comprobar(f"{nombre}: mismo resultado con y sin la capa", directo == con == [esperada] and directo_h == con_h,
              f"(sin capa {directo}, con capa {con}; con pérdida de 3 fotogramas: {directo_h} / {con_h})")

print("\n=== Filtro de proporciones y buscador de caras ===")
from manos_robustas import _plausible, _caras_haar
formas = {"abierta": mano_sint("imaq", "abierto"), "puño": mano_sint("", "cerrado"),
          "V": mano_sint("im", "cerrado", apertura=0.5), "índice+pulgar": mano_sint("i", "abierto"),
          "inclinada 140°": mano_sint("imaq", "abierto", angulo=140), "boca abajo": mano_sint("imaq", "abierto", angulo=180)}
malas = [n for n, f in formas.items() if not _plausible(np.array(f), 4 / 3)]
comprobar("manos reales de varias formas pasan el filtro", not malas, f"(rechazadas: {malas})")
basura = np.random.default_rng(5).random((21, 3))
comprobar("puntos al azar NO pasan el filtro", not _plausible(basura, 4 / 3))
buscar = _caras_haar()
comprobar("el buscador de caras de OpenCV está disponible", buscar is not None and buscar(np.zeros((360, 640, 3), np.uint8)) == [])

print(f"\nRESULTADO: {sum(bool(x) for x in resultados_pruebas)}/{len(resultados_pruebas)} pruebas sintéticas correctas")
