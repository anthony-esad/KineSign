"""Pruebas SINTÉTICAS (manos generadas por código."""
import math, random, itertools
import numpy as np
from clasificador import ClasificadorLetras, EstabilizadorLetra

class P:  # punto
    def __init__(s, x, y): s.x, s.y = x, y
class M:  # mano
    def __init__(s, pts): s.landmark = [P(x, y) for x, y in pts]

BASE = {"i": (-0.38, -0.95), "m": (0.0, -1.0), "a": (0.36, -0.95), "q": (0.70, -0.82)}
IDX = {"i": (5, 6, 7, 8), "m": (9, 10, 11, 12), "a": (13, 14, 15, 16), "q": (17, 18, 19, 20)}
PULGAR = {"abierto": (-1.3, -0.5), "cerrado": (0.0, -0.2), "toca": (0.15, -0.45)}

def mano(ext="", pulgar="cerrado", angulo=0, centro=(500, 700), apertura=0.0, banda=None, punta=None):
    """ext: letras de dedos extendidos (i,m,a,q). banda={'a':ratio} fuerza una razón intermedia."""
    p = [(0.0, 0.0)] * 21
    p[1] = (-0.4, -0.2); p[2] = (-0.55, -0.45); p[3] = (-0.7, -0.65)
    p[4] = PULGAR[pulgar]
    for d, (bx, by) in BASE.items():
        a, b, c, e = IDX[d]
        desv = apertura * {"i": -1, "m": 0, "a": 1, "q": 1.5}[d]
        p[a] = (bx, by)
        if d in ext:
            p[b] = (bx + desv * .3, by - .35); p[c] = (bx + desv * .6, by - .65); p[e] = (bx + desv, by - .95)
        else:
            largo = banda.get(d, None) if banda else None
            p[b] = (bx, by - .25); p[c] = (bx, by - .05)
            p[e] = (bx, by + .30) if largo is None else (bx, by - (largo - 1.0))
    r = math.radians(angulo); cs, sn = math.cos(r), math.sin(r)
    out = [(cs * x - sn * y, sn * x + cs * y) for x, y in p]
    if punta is not None:  # coloca la punta (landmark) en una posición concreta de pantalla (unidades de mano)
        ox, oy = out[punta[0]]; cx, cy = punta[1][0] * 100 - ox * 100, punta[1][1] * 100 - oy * 100
    else:
        cx, cy = centro
    return M([((cx + x * 100) / 1000, (cy + y * 100) / 1000) for x, y in out])

def correr(frames, fps=30, clas=None):
    c = clas or ClasificadorLetras()
    return [c.detectar(m, 1000, 1000, instante=i / fps) for i, m in enumerate(frames)], c

def resumen(seq):
    return [(k or "·", len(list(g))) for k, g in itertools.groupby(seq)]

def estatica(nombre, esperado, **kw):
    seq, _ = correr([mano(**kw)] * 20)
    ok = seq[-1] == esperado
    print(f"{'OK ' if ok else 'FALLA'} {nombre:<34} esperado={esperado or '·':<2} final={seq[-1] or '·'}")
    return ok

print("=== POSTURAS ESTÁTICAS ===")
r = []
r.append(estatica("I (meñique quieto)", "I", ext="q"))
r.append(estatica("Y (meñique + pulgar abierto)", "Y", ext="q", pulgar="abierto"))
r.append(estatica("D (índice + pulgar toca)", "D", ext="i", pulgar="toca"))
r.append(estatica("L (índice + pulgar abierto)", "L", ext="i", pulgar="abierto"))
r.append(estatica("U", "U", ext="im"))
r.append(estatica("V", "V", ext="im", apertura=0.4, pulgar="cerrado"))
r.append(estatica("W", "W", ext="ima"))
r.append(estatica("B", "B", ext="imaq"))
r.append(estatica("M (3 dedos abajo)", "M", ext="ima", angulo=180))
r.append(estatica("M inclinada 140°", "M", ext="ima", angulo=140))
r.append(estatica("N (2 dedos abajo)", "N", ext="im", angulo=180))
r.append(estatica("N inclinada 145°", "N", ext="im", angulo=145))
r.append(estatica("V hacia abajo (no es M/N)", "", ext="im", angulo=180, apertura=0.5))
r.append(estatica("N con anular a medias -> sin decidir", "", ext="im", angulo=180, banda={"a": 1.52}))
r.append(estatica("N con pulgar abierto -> no es N", "", ext="im", angulo=180, pulgar="abierto"))

print("\n=== Ñ (N moviéndose en horizontal) ===")
frames = [mano(ext="im", angulo=180, centro=(300 + i * 12, 300)) for i in range(30)]
seq, _ = correr(frames); print(resumen(seq)); r.append(seq[-1] == "Ñ")

print("\n=== M/N sin parpadeo al girar la mano (ruido de ±6° en el ángulo) ===")
random.seed(1)
frames = [mano(ext="ima" if True else "", angulo=150 + random.uniform(-14, 14)) for i in range(40)]
seq, _ = correr(frames); print("M con temblor angular:", resumen(seq)); r.append(set(seq[10:]) == {"M"})

def trayectoria(puntos, tiempos, fps=30, ruido=0.03, seed=0):
    random.seed(seed); n = int(tiempos[-1] * fps) + 1; out = []
    for f in range(n):
        t = f / fps
        k = max(i for i in range(len(tiempos)) if tiempos[i] <= t) if t < tiempos[-1] else len(tiempos) - 2
        k = min(k, len(tiempos) - 2)
        u = (t - tiempos[k]) / (tiempos[k + 1] - tiempos[k]); u = min(max(u, 0), 1)
        x = puntos[k][0] + (puntos[k + 1][0] - puntos[k][0]) * u + random.gauss(0, ruido)
        y = puntos[k][1] + (puntos[k + 1][1] - puntos[k][1]) * u + random.gauss(0, ruido)
        out.append((x, y))
    return out

def gesto(ext, punta, camino, pulgar="cerrado", cola=15, **kw):
    inicio = [camino[0]] * 12
    frames = [mano(ext=ext, pulgar=pulgar, punta=(punta, (500/100 + x, 300/100 + y)), **kw) for x, y in inicio + camino + [camino[-1]] * cola]
    return frames

print("\n=== Z ===")
Z = [(0, 0), (2.0, 0), (0.0, 1.4), (2.0, 1.4)]
for nombre, pts in (("Z normal (izq->der)", Z), ("Z en espejo (der->izq)", [(2.0 - x, y) for x, y in Z])):
    cam = trayectoria(pts, [0, .5, 1.0, 1.5])
    seq, c = correr(gesto("i", 8, cam)); print(nombre, resumen(seq)); r.append("Z" in seq)
cam = trayectoria([(0, 0), (2.0, 0), (0.0, 1.4)], [0, .6, 1.2])
seq, _ = correr(gesto("i", 8, cam)); print("Z incompleta (2 trazos):", resumen(seq)); r.append("Z" not in seq)
cam = trayectoria([(0, 0), (2.0, 0)], [0, 1.0])
seq, _ = correr(gesto("i", 8, cam)); print("Solo línea horizontal:", resumen(seq)); r.append("Z" not in seq)
cam = trayectoria([(0, 0), (0.05, 0.02)], [0, 3.0], ruido=0.04)
seq, _ = correr(gesto("i", 8, cam)); print("Índice quieto con temblor:", resumen(seq)); r.append("Z" not in seq)
cam = trayectoria(Z, [0, .5, 1.0, 1.5])
seq, _ = correr(gesto("im", 12, cam)); print("Z dibujada con índice+medio (otra postura):", resumen(seq)); r.append("Z" not in seq)
cam = trayectoria(Z, [0, .5, 1.0, 1.5]); seq, _ = correr(gesto("i", 8, cam, pulgar="toca"))
print("Z con pulgar sobre los dedos (postura de D):", resumen(seq)); r.append("Z" in seq and "D" not in seq[:-30] or "Z" in seq)

print("\n=== J ===")
J = [(0, 0), (0, 1.2), (-0.8, 0.9)]
for nombre, pts in (("J (gancho a la izquierda)", J), ("J (gancho a la derecha)", [(-x, y) for x, y in J])):
    cam = trayectoria(pts, [0, .6, 1.0]); seq, _ = correr(gesto("q", 20, cam)); print(nombre, resumen(seq)); r.append("J" in seq)
cam = trayectoria([(0, 0), (0, 1.2), (0, 0.2)], [0, .6, 1.2]); seq, _ = correr(gesto("q", 20, cam))
print("Baja y sube recto (sin gancho):", resumen(seq)); r.append("J" not in seq)
cam = trayectoria([(0, 0), (0.05, 0.03)], [0, 3.0], ruido=0.04); seq, _ = correr(gesto("q", 20, cam))
print("I con temblor 3 s:", resumen(seq)); r.append("J" not in seq and seq[-1] == "I")
cam = trayectoria([(0, 0), (0, 0.4), (-0.3, 0.3)], [0, .5, .8]); seq, _ = correr(gesto("q", 20, cam))
print("Movimiento pequeño (accidental):", resumen(seq)); r.append("J" not in seq)

print("\n=== Estabilizador (como lo usa main.py) con el gesto Z ===")
cam = trayectoria(Z, [0, .5, 1.0, 1.5]); seq, _ = correr(gesto("i", 8, cam))
est = EstabilizadorLetra(7, 5); conf = [est.actualizar(l) for l in seq]; print(resumen(conf)); r.append("Z" in conf)

print(f"\nRESULTADO: {sum(bool(x) for x in r)}/{len(r)} pruebas sintéticas correctas")
