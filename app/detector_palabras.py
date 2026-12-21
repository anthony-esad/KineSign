"""
detector_palabras.py  -  Reconocimiento dinámico de 7 señas LSEC
(HOLA, GRACIAS, POR FAVOR, SÍ, NO, AYUDA, CHAO).

Reemplaza a la clase DetectorDinamicoLSEC de senavoz.py con la MISMA interfaz:
    procesar(multi_landmarks, lateralidades) -> 7 valores (igual que antes)

Qué cambió respecto a la versión anterior (según los videos de referencia):
  * Dedos extendidos/doblados se miden por distancia a la muñeca, no por "punta
    más arriba que la articulación": ahora funciona con la mano horizontal
    (POR FAVOR sobre el pecho) o inclinada.
  * Las manos se siguen por "casillas" (no por izquierda/derecha, que MediaPipe
    cambia de un fotograma a otro).
  * Si la mano desaparece unos instantes (movimiento rápido, manos tapándose en
    GRACIAS/AYUDA) NO se borra el historial hasta pasar 'hueco_max' segundos.
  * Los movimientos se cuentan con un contador de vaivenes con amplitud mínima
    (inmune al temblor) en lugar de comparar fotograma a fotograma.
  * SÍ se detecta por el cabeceo de la muñeca (cambio de tamaño aparente de la
    palma + ángulo), porque ese gesto ocurre hacia la cámara y casi no cambia
    el ángulo en 2D.
  * POR FAVOR usa giro acumulado real (≥ ~1 vuelta, sentido constante).
  * AYUDA y GRACIAS se distinguen por el pulgar arriba; ambas toleran que
    MediaPipe pierda una mano cuando quedan superpuestas.
  * Todos los umbrales están juntos en UMBRALES para calibrarlos fácilmente.
  * procesar() acepta 'ahora' opcional para reproducir videos sin cámara.
"""

import time
from collections import deque

import numpy as np

# Índices de MediaPipe Hands
MUNECA = 0
PULGAR_PUNTA = 4
INDICE_NUDILLO, INDICE_PUNTA = 5, 8
MEDIO_NUDILLO, MEDIO_PUNTA = 9, 12
ANULAR_NUDILLO, ANULAR_PUNTA = 13, 16
MENIQUE_NUDILLO, MENIQUE_PUNTA = 17, 20

UMBRALES = dict(
    # --- tiempos (segundos) ---
    ventana_max=3.0,        # historial que se conserva
    ventana_min=0.90,       # mano visible mínimo este tiempo antes de decidir
    hueco_max=0.50,         # sin mano más de esto => se borra el historial
    confirmacion=0.30,      # la seña debe mantenerse válida este tiempo
    cooldown=2.50,          # pausa tras anunciar una palabra
    # --- forma de la mano ---
    ext=1.45,               # punta/nudillo (dist. a muñeca) > ext  => dedo extendido
    pulgar=1.55,            # dist(punta pulgar, muñeca)/dist(nudillo pulgar, muñeca) > pulgar => pulgar fuera
    apertura_abierta=1.45,  # mano abierta: apertura media mínima
    # --- HOLA (igual que la versión anterior, que ya funcionaba) ---
    hola_y_max=0.70, hola_abierta=1.55, hola_cerrada=1.25,
    # --- CHAO ---
    chao_y_max=0.65, chao_amp=0.45, chao_vaivenes=4, chao_apertura_min=1.30,
    # --- NO (índice y medio se abren/juntan) ---
    no_amp=0.25, no_amp_tres=0.20, no_vaivenes=3, no_frac_v=0.65,
    # --- SÍ (puño que cabecea) ---
    si_frac_puno=0.80, si_vaivenes=3, si_amp_tam=0.10, si_amp_ang=0.22, si_viaje_max=3.0, si_amp_pitch=0.35,
    # --- POR FAVOR (círculos) ---
    pf_frac_abierta=0.75, pf_y_min=0.30, pf_vueltas=0.85, pf_radio_min=0.35,
    # --- dos manos ---
    sep_contacto=2.2,       # distancia entre centros (en tamaños de palma) = manos juntas / apegadas
    sep_min_contacto=0.80,  # distancia mínima entre puntos clave (dedos/nudillos) en contacto
    sep_aproximacion=0.75,  # cuánto deben acercarse para GRACIAS
    ayuda_frames=5, ayuda_frac=0.25,
    relevo=0.50,            # tras anunciar, la misma palabra exige dejar de hacer la seña este tiempo
)


class DetectorDinamicoLSEC:

    def __init__(self, aspecto=4 / 3, umbrales=None):
        self.aspecto = aspecto          # ancho/alto de la imagen (corrige distancias)
        self.u = dict(UMBRALES)
        if umbrales:
            self.u.update(umbrales)
        self.buffer = deque()
        self._slots = {}                # casilla -> (último centro, último t)
        self._siguiente = 0
        self._ultimo_visto = 0.0
        self.cooldown_hasta = 0.0
        self.tiempo_mostrar_hasta = 0.0
        self.palabra_mostrada = ""
        self.texto_mostrada = ""
        self.conf_mostrada = 0.0
        self.guia_accion = "Esperando mano..."
        self._cand = None
        self._cand_desde = 0.0
        self._cand_ultimo = 0.0
        self._bloqueada = None          # palabra recién anunciada
        self._bloq_libre_desde = None

    # ------------------------------------------------------------------
    #  Características de una mano
    # ------------------------------------------------------------------
    def extraer_caracteristicas_mano(self, puntos, lateralidad="Right"):
        u, a = self.u, self.aspecto
        P = np.array([(p.x * a, p.y) for p in puntos], dtype=float)

        def dist(i, j):
            return float(np.linalg.norm(P[i] - P[j]))

        tam = max(dist(MEDIO_NUDILLO, MUNECA), 0.04)
        pares = ((INDICE_PUNTA, INDICE_NUDILLO), (MEDIO_PUNTA, MEDIO_NUDILLO),
                 (ANULAR_PUNTA, ANULAR_NUDILLO), (MENIQUE_PUNTA, MENIQUE_NUDILLO))
        razones = [dist(p, MUNECA) / max(dist(n, MUNECA), 1e-6) for p, n in pares]
        ext = [r > u['ext'] for r in razones]
        n_ext = sum(ext)
        apertura = sum(dist(p, MUNECA) for p, _ in pares) / 4.0 / tam

        pulgar_fuera = (dist(PULGAR_PUNTA, MUNECA) / max(dist(2, MUNECA), 1e-6) > u['pulgar']
                        and dist(PULGAR_PUNTA, MENIQUE_NUDILLO) / tam > 0.80)
        pulgar_arriba = (n_ext <= 1 and pulgar_fuera and
                         P[PULGAR_PUNTA][1] < P[INDICE_NUDILLO][1] - 0.15 * tam)
        abierta = n_ext >= 3 and apertura > u['apertura_abierta']
        puno = n_ext == 0 and not pulgar_arriba
        v_activa = (razones[0] > 1.3 and razones[1] > 1.3 and
                    razones[2] < 1.35 and razones[3] < 1.35)

        d_pi, d_pm = dist(PULGAR_PUNTA, INDICE_PUNTA) / tam, dist(PULGAR_PUNTA, MEDIO_PUNTA) / tam
        d_im = dist(INDICE_PUNTA, MEDIO_PUNTA) / tam
        pitch = (puntos[MEDIO_NUDILLO].z - puntos[MUNECA].z) * a / tam   # inclinación de la palma hacia la cámara
        centro = P[[MUNECA, INDICE_NUDILLO, MEDIO_NUDILLO, ANULAR_NUDILLO, MENIQUE_NUDILLO]].mean(axis=0)
        pts_contacto = P[[0, 4, 5, 8, 9, 12, 13, 17, 20]]
        vec = P[MEDIO_NUDILLO] - P[MUNECA]
        if abs(vec[1]) > abs(vec[0]):
            orient = "ARRIBA" if vec[1] < 0 else "ABAJO"
        else:
            orient = "LADO"
        solo_indice = ext[0] and not ext[1] and not ext[2] and not ext[3] and not pulgar_fuera
        l_activa = ext[0] and not ext[1] and not ext[2] and not ext[3] and pulgar_fuera
        solo_menique = not ext[0] and not ext[1] and not ext[2] and ext[3] and not pulgar_fuera
        shaka_y = not ext[0] and not ext[1] and not ext[2] and ext[3] and pulgar_fuera
        rock_activa = ext[0] and not ext[1] and not ext[2] and ext[3] and not pulgar_fuera
        ily_activa = ext[0] and not ext[1] and not ext[2] and ext[3] and pulgar_fuera
        ok_pinza = (d_pi < 0.48) and ext[1] and ext[2] and ext[3]
        tres_dedos = ext[0] and ext[1] and ext[2] and not ext[3]
        return {
            'centro': centro, 'pts_contacto': pts_contacto, 'tam': tam, 'apertura': apertura, 'n_ext': n_ext,
            'abierta': abierta, 'puno': puno, 'pulgar_arriba': pulgar_arriba, 'orient': orient,
            'solo_indice': solo_indice, 'l_activa': l_activa, 'solo_menique': solo_menique,
            'shaka_y': shaka_y, 'rock_activa': rock_activa, 'ily_activa': ily_activa,
            'ok_pinza': ok_pinza, 'tres_dedos': tres_dedos,
            'v_activa': v_activa, 'd_ind_med': d_im, 'abre_tres': (d_im + d_pi + d_pm) / 3.0, 'pitch': pitch,
            'angulo': float(np.arctan2(vec[1], vec[0])), 'lateralidad': lateralidad,
        }

    # ------------------------------------------------------------------
    #  Utilidades de señal
    # ------------------------------------------------------------------
    @staticmethod
    def _suavizar(v, k=3):
        v = np.asarray(v, dtype=float)
        if len(v) < k:
            return v
        return np.convolve(np.pad(v, (k // 2, k // 2), mode='edge'), np.ones(k) / k, mode='valid')

    @staticmethod
    def _vaivenes(v, amp):
        """Cuenta cambios de sentido con amplitud >= amp (ignora temblor)."""
        if len(v) < 4:
            return 0
        ref, sentido, n = v[0], 0, 0
        for x in v[1:]:
            if sentido == 0:
                if x - ref >= amp:
                    sentido, ref, n = 1, x, 1
                elif ref - x >= amp:
                    sentido, ref, n = -1, x, 1
            elif sentido == 1:
                if x > ref:
                    ref = x
                elif ref - x >= amp:
                    sentido, ref, n = -1, x, n + 1
            else:
                if x < ref:
                    ref = x
                elif x - ref >= amp:
                    sentido, ref, n = 1, x, n + 1
        return n

    @staticmethod
    def _ult(serie, seg):
        if not serie:
            return []
        corte = serie[-1][0] - seg
        return [s for s in serie if s[0] >= corte]

    def _es_circular(self, xs, ys, tam):
        u = self.u
        P = np.column_stack([self._suavizar(xs), self._suavizar(ys)])
        d = P - P.mean(axis=0)
        r = np.hypot(d[:, 0], d[:, 1])
        if r.mean() < u['pf_radio_min'] * tam or r.std() / max(r.mean(), 1e-6) > 0.6:
            return False
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        total = th[-1] - th[0]
        if abs(total) < 2 * np.pi * u['pf_vueltas']:
            return False
        if np.mean(np.sign(np.diff(th)) == np.sign(total)) < 0.7:
            return False
        ev = np.linalg.eigvalsh(np.cov(d.T))
        return ev[0] >= 0.12 * ev[1]

    # ------------------------------------------------------------------
    #  Señas de una mano (cada una recibe la serie [(t, caract.), ...])
    # ------------------------------------------------------------------
    def _hola(self, serie):
        u = self.u
        s = self._ult(serie, 1.4)
        if len(s) < 12 or not s[-1][1]['abierta'] or s[-1][1]['centro'][1] >= u['hola_y_max']:
            return False
        ap = [f['apertura'] for _, f in s]
        i = int(np.argmin(ap))
        if not 3 <= i <= len(ap) - 3:
            return False
        return (any(a > u['hola_abierta'] for a in ap[:i]) and ap[i] < u['hola_cerrada'] and
                any(a > u['hola_abierta'] for a in ap[i:]))

    def _chao(self, serie):
        u = self.u
        s = self._ult(serie, 1.8)
        if len(s) < 14 or s[-1][1]['centro'][1] > u['chao_y_max']:
            return False
        fs = [f for _, f in s]
        if sum(f['abierta'] for f in fs) < 0.85 * len(fs):
            return False
        if min(f['apertura'] for f in fs) < u['chao_apertura_min']:
            return False
        tam = float(np.median([f['tam'] for f in fs]))
        xs = self._suavizar([f['centro'][0] / tam for f in fs])
        ys = [f['centro'][1] / tam for f in fs]
        rx, ry = xs.max() - xs.min(), max(ys) - min(ys)
        return self._vaivenes(xs, u['chao_amp']) >= u['chao_vaivenes'] and ry < 0.7 * rx

    def _no(self, serie):
        u = self.u
        s = self._ult(serie, 2.2)
        if len(s) < 14:
            return False
        fs = [f for _, f in s]
        if sum(f['v_activa'] for f in fs) < u['no_frac_v'] * len(fs):
            return False
        return (self._vaivenes(self._suavizar([f['d_ind_med'] for f in fs]), u['no_amp']) >= u['no_vaivenes'] or
                self._vaivenes(self._suavizar([f['abre_tres'] for f in fs]), u['no_amp_tres']) >= u['no_vaivenes'])

    def _si(self, serie):
        u = self.u
        s = self._ult(serie, 2.0)
        if len(s) < 14:
            return False
        fs = [f for _, f in s]
        if sum(f['puno'] for f in fs) < u['si_frac_puno'] * len(fs):
            return False
        tam = float(np.median([f['tam'] for f in fs]))
        c = np.array([f['centro'] for f in fs])
        if np.ptp(c[:, 0]) / tam > u['si_viaje_max'] or np.ptp(c[:, 1]) / tam > u['si_viaje_max']:
            return False                       # el puño viaja: no es un cabeceo
        escala = self._suavizar([f['tam'] / tam for f in fs])
        ang = self._suavizar(np.unwrap([f['angulo'] for f in fs]))
        pitch = self._suavizar([f['pitch'] for f in fs])
        return (self._vaivenes(escala, u['si_amp_tam']) >= u['si_vaivenes'] or
                self._vaivenes(ang, u['si_amp_ang']) >= u['si_vaivenes'] or
                self._vaivenes(pitch, u['si_amp_pitch']) >= u['si_vaivenes'])

    def _por_favor(self, serie):
        u = self.u
        s = self._ult(serie, 2.4)
        if len(s) < 16:
            return False
        fs = [f for _, f in s]
        if sum(f['abierta'] for f in fs) < u['pf_frac_abierta'] * len(fs):
            return False
        if fs[-1]['centro'][1] < u['pf_y_min']:
            return False
        tam = float(np.median([f['tam'] for f in fs]))
        c = np.array([f['centro'] for f in fs])
        return self._es_circular(c[:, 0], c[:, 1], tam)

    # ------------------------------------------------------------------
    #  Señas de dos manos: AYUDA y GRACIAS
    # ------------------------------------------------------------------
    def _dos_manos(self, ahora):
        u = self.u
        ventana = [fr for fr in self.buffer if fr['t'] >= ahora - 2.5]
        cuenta = {}
        for fr in ventana:
            for s in fr['h']:
                cuenta[s] = cuenta.get(s, 0) + 1
        if len(cuenta) < 2:
            return None
        sa, sb = sorted(cuenta, key=cuenta.get, reverse=True)[:2]

        pares, ult = [], None
        for fr in ventana:
            h = fr['h']
            if sa in h and sb in h:
                tam_m = max((h[sa]['tam'] + h[sb]['tam']) / 2.0, 1e-4)
                sep = float(np.linalg.norm(h[sa]['centro'] - h[sb]['centro']) / tam_m)
                diff_pts = h[sa]['pts_contacto'][:, None, :] - h[sb]['pts_contacto'][None, :, :]
                sep_min = float(np.min(np.linalg.norm(diff_pts, axis=-1)) / tam_m)
                ult = (fr['t'], h[sa], h[sb], sep, sep_min)
                pares.append(ult)
            elif ult and (sa in h or sb in h) and (ult[3] <= 2.5 or ult[4] <= 0.90) and fr['t'] - ult[0] <= 1.2:
                # una mano quedó tapada por la otra al juntarse: se conserva su última postura
                pares.append((fr['t'], h.get(sa, ult[1]), h.get(sb, ult[2]), ult[3], ult[4]))
        if len(pares) < 6 or pares[-1][0] - pares[0][0] < 0.35:
            return None

        seps = np.array([p[3] for p in pares])
        seps_min = np.array([p[4] for p in pares])
        k = max(3, len(seps) // 5)
        sep_fin = float(np.median(seps[-k:]))
        sep_min_fin = float(np.median(seps_min[-k:]))
        en_contacto = (sep_fin <= u['sep_contacto']) or (sep_min_fin <= u['sep_min_contacto'])
        if not en_contacto:
            return None

        # AYUDA: una mano con pulgar arriba junto o apoyada sobre la otra mano
        con_pulgar = [p for p in pares if (p[3] <= 2.5 or p[4] <= 0.90) and (
            (p[1]['pulgar_arriba'] and (p[2]['abierta'] or p[2]['n_ext'] >= 1)) or
            (p[2]['pulgar_arriba'] and (p[1]['abierta'] or p[1]['n_ext'] >= 1)))]
        if len(con_pulgar) >= u['ayuda_frames'] and len(con_pulgar) >= u['ayuda_frac'] * len(pares):
            return "AYUDA"

        # GRACIAS: una mano plana viaja hacia la otra o se posa encima
        a0 = np.array([p[1]['centro'] for p in pares]); b0 = np.array([p[2]['centro'] for p in pares])
        tam = float(np.median([p[1]['tam'] for p in pares]))
        mov_a = np.linalg.norm(a0[-1] - a0[0]); mov_b = np.linalg.norm(b0[-1] - b0[0])
        mueve_a = mov_a >= mov_b
        mover, base = (1, 2) if mueve_a else (2, 1)
        recorrido, recorrido_base = max(mov_a, mov_b) / tam, min(mov_a, mov_b) / tam
        sep_ini = float(np.max(seps[:max(3, int(len(seps) * 0.4))]))
        plana = np.mean([p[mover]['abierta'] or p[mover]['n_ext'] >= 2 for p in pares]) >= 0.4
        if (((sep_ini - sep_fin >= u['sep_aproximacion'] and recorrido >= 0.9) or
             ((sep_fin <= 1.65 or sep_min_fin <= 0.75) and recorrido >= 0.75)) and
                recorrido_base <= 0.85 * recorrido and plana):
            return "GRACIAS"

        # POR FAVOR (bimanual): ambas palmas juntas / muy apegadas y relativamente quietas
        ambas_abiertas = np.mean([
            (p[1]['abierta'] or p[1]['n_ext'] >= 3) and (p[2]['abierta'] or p[2]['n_ext'] >= 3)
            for p in pares[-max(4, len(pares) // 2):]
        ]) >= 0.65
        if (sep_fin <= 1.75 or sep_min_fin <= 0.75) and ambas_abiertas and max(mov_a, mov_b) / tam < 0.85:
            return "POR FAVOR"
        return None

    # ------------------------------------------------------------------
    #  Señas de dos manos SEPARADAS (CONADIS Frases Comunes, sin juntar)
    # ------------------------------------------------------------------
    def _dos_manos_separadas(self, ahora):
        ventana = [fr for fr in self.buffer if fr['t'] >= ahora - 1.8]
        pares = []
        for fr in ventana:
            h = fr['h']
            if len(h) >= 2:
                claves = list(h.keys())[:2]
                fa, fb = h[claves[0]], h[claves[1]]
                tam_m = max((fa['tam'] + fb['tam']) / 2.0, 1e-4)
                sep = float(np.linalg.norm(fa['centro'] - fb['centro']) / tam_m)
                pares.append((fr['t'], fa, fb, sep, tam_m))

        if len(pares) < 8 or pares[-1][0] - pares[0][0] < 0.40:
            return None

        seps = np.array([p[3] for p in pares])
        sep_media = float(np.median(seps[-max(4, len(seps) // 2):]))
        if sep_media < 2.1:
            return None

        tam = float(np.median([p[4] for p in pares]))
        a0 = np.array([p[1]['centro'] for p in pares])
        b0 = np.array([p[2]['centro'] for p in pares])
        mov_a = float(np.linalg.norm(a0[-1] - a0[0]) / tam)
        mov_b = float(np.linalg.norm(b0[-1] - b0[0]) / tam)
        dy_a = float(np.ptp(a0[:, 1]) / tam)
        dy_b = float(np.ptp(b0[:, 1]) / tam)
        dx_a = float(np.ptp(a0[:, 0]) / tam)
        dx_b = float(np.ptp(b0[:, 0]) / tam)

        ult = pares[-max(5, len(pares) // 2):]

        # 1. ¿ESTÁ BIEN?: ambas manos separadas con pulgar arriba, quietas
        if (np.mean([p[1]['pulgar_arriba'] and p[2]['pulgar_arriba'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "¿ESTÁ BIEN?"

        # 2. ¿QUÉ HORARIO TIENE?: ambas manos separadas con solo el índice levantado
        if (np.mean([p[1]['solo_indice'] and p[2]['solo_indice'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "¿QUÉ HORARIO TIENE?"

        # 3. ¿CÓMO TE SIENTES?: ambas manos separadas en "V" (índice y medio)
        if (np.mean([p[1]['v_activa'] and p[2]['v_activa'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "¿CÓMO TE SIENTES?"

        # 4. ¿CUÁNTO DINERO NECESITA?: ambas manos separadas con 3 dedos extendidos
        if (np.mean([p[1]['tres_dedos'] and p[2]['tres_dedos'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "¿CUÁNTO DINERO NECESITA?"

        # 5. ¿QUÉ VA A PAGAR?: ambas manos separadas en "L" (pulgar + índice)
        if (np.mean([p[1]['l_activa'] and p[2]['l_activa'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "¿QUÉ VA A PAGAR?"

        # 6. ABRIR CUENTA: ambas manos separadas en "Y" / shaka (pulgar + meñique)
        if (np.mean([p[1]['shaka_y'] and p[2]['shaka_y'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "ABRIR CUENTA"

        # 7. ¿DÓNDE ESTUDIÓ?: ambas manos separadas con solo el meñique extendido
        if (np.mean([p[1]['solo_menique'] and p[2]['solo_menique'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "¿DÓNDE ESTUDIÓ?"

        # 8. ¿QUIÉN ME PUEDE AYUDAR?: ambas manos separadas con índice + meñique ("Rock")
        if (np.mean([p[1]['rock_activa'] and p[2]['rock_activa'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "¿QUIÉN ME PUEDE AYUDAR?"

        # 9. BANCO: ambas manos separadas en gesto OK / pinza (pulgar-índice + 3 dedos)
        if (np.mean([p[1]['ok_pinza'] and p[2]['ok_pinza'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "BANCO"

        # 10. MUCHO GUSTO (presentación): ambas manos separadas en "ILY" (pulgar + índice + meñique)
        if (np.mean([p[1]['ily_activa'] and p[2]['ily_activa'] for p in ult]) >= 0.70
                and max(mov_a, mov_b) < 0.85):
            return "MUCHO GUSTO"

        # 11. MI NOMBRE ES (presentación): una mano en puño y la otra en "V", separadas
        if (np.mean([
                (p[1]['puno'] and p[2]['v_activa']) or (p[2]['puno'] and p[1]['v_activa'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "MI NOMBRE ES"

        # 12. SOY DE ECUADOR (presentación): una mano con solo índice y la otra abierta, separadas
        if (np.mean([
                (p[1]['solo_indice'] and p[2]['abierta']) or (p[2]['solo_indice'] and p[1]['abierta'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "SOY DE ECUADOR"

        # 13. ENCANTADO DE CONOCERTE (presentación): una mano con pulgar arriba y la otra abierta, separadas
        if (np.mean([
                (p[1]['pulgar_arriba'] and p[2]['abierta']) or (p[2]['pulgar_arriba'] and p[1]['abierta'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "ENCANTADO DE CONOCERTE"

        # 14. SOY ESTUDIANTE (presentación): una mano en "L" y la otra en "V", separadas
        if (np.mean([
                (p[1]['l_activa'] and p[2]['v_activa']) or (p[2]['l_activa'] and p[1]['v_activa'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "SOY ESTUDIANTE"

        # 15. TENGO VEINTE AÑOS (presentación): una mano en puño y la otra con 3 dedos, separadas
        if (np.mean([
                (p[1]['puno'] and p[2]['tres_dedos']) or (p[2]['puno'] and p[1]['tres_dedos'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "TENGO VEINTE AÑOS"

        # 16. VIVO EN RIOBAMBA (presentación): una mano en "L" y la otra abierta, separadas
        if (np.mean([
                (p[1]['l_activa'] and p[2]['abierta']) or (p[2]['l_activa'] and p[1]['abierta'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "VIVO EN RIOBAMBA"

        # 17. ESTUDIO INGENIERÍA (presentación): una mano con 3 dedos y la otra abierta, separadas
        if (np.mean([
                (p[1]['tres_dedos'] and p[2]['abierta']) or (p[2]['tres_dedos'] and p[1]['abierta'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "ESTUDIO INGENIERÍA"

        # 18. ME GUSTA APRENDER (presentación): una mano en "Y" (shaka) y la otra abierta, separadas
        if (np.mean([
                (p[1]['shaka_y'] and p[2]['abierta']) or (p[2]['shaka_y'] and p[1]['abierta'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "ME GUSTA APRENDER"

        # 19. TRABAJO Y ESTUDIO (presentación): una mano en "OK" y la otra en puño, separadas
        if (np.mean([
                (p[1]['ok_pinza'] and p[2]['puno']) or (p[2]['ok_pinza'] and p[1]['puno'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "TRABAJO Y ESTUDIO"

        # 20. HABLO LENGUA DE SEÑAS (presentación): una mano en "V" y la otra abierta, separadas
        if (np.mean([
                (p[1]['v_activa'] and p[2]['abierta']) or (p[2]['v_activa'] and p[1]['abierta'])
                for p in ult]) >= 0.70 and max(mov_a, mov_b) < 0.85):
            return "HABLO LENGUA DE SEÑAS"

        ambas_abiertas = np.mean([
            (p[1]['abierta'] or p[1]['n_ext'] >= 4) and (p[2]['abierta'] or p[2]['n_ext'] >= 4)
            for p in ult
        ]) >= 0.75
        if not ambas_abiertas:
            return None

        # 5. ¿EN QUÉ LE PUEDO AYUDAR?: ambas manos abiertas se separan horizontalmente hacia afuera
        sep_ini = float(np.median(seps[:max(3, len(seps) // 3)]))
        sep_fin = float(np.median(seps[-max(3, len(seps) // 3):]))
        if (sep_fin - sep_ini) >= 0.85 and dx_a > 0.45 and dx_b > 0.45:
            return "¿EN QUÉ LE PUEDO AYUDAR?"

        # 6. BUENOS DÍAS: dos manos abiertas separadas, quietas y hacia arriba
        if max(mov_a, mov_b) < 0.70:
            orients_1 = [p[1]['orient'] for p in ult]
            orients_2 = [p[2]['orient'] for p in ult]
            if orients_1.count("ARRIBA") >= len(ult) * 0.7 and orients_2.count("ARRIBA") >= len(ult) * 0.7:
                return "BUENOS DÍAS"

        return None

    # ------------------------------------------------------------------
    #  Seguimiento de manos por casillas
    # ------------------------------------------------------------------
    def _asignar(self, manos, ahora):
        for s in [s for s, (_, t) in self._slots.items() if ahora - t > 1.0]:
            del self._slots[s]
        cand = sorted(
            (float(np.linalg.norm(f['centro'] - c)), i, s)
            for i, f in enumerate(manos) for s, (c, t) in self._slots.items())
        res, usados_i, usados_s = {}, set(), set()
        for d, i, s in cand:
            lim = 0.35 + 1.0 * (ahora - self._slots[s][1])
            if d > lim or i in usados_i or s in usados_s:
                continue
            res[s] = manos[i]; usados_i.add(i); usados_s.add(s)
        for i, f in enumerate(manos):
            if i not in usados_i:
                res[self._siguiente] = f; self._siguiente += 1
        for s, f in res.items():
            self._slots[s] = (f['centro'], ahora)
        return res

    def _reiniciar_historial(self):
        self.buffer.clear()
        self._slots.clear()
        self._cand = None

    # ------------------------------------------------------------------
    #  Interfaz principal
    # ------------------------------------------------------------------
    def _salida(self, disparo=None):
        n, t, c = disparo if disparo else (None, None, 0.0)
        return n, t, c, self.palabra_mostrada, self.texto_mostrada, self.conf_mostrada, self.guia_accion

    def procesar(self, multi_landmarks, lateralidades=None, ahora=None):
        try:
            return self._procesar(multi_landmarks, lateralidades, ahora)
        except Exception as error:      # un fallo de reconocimiento nunca debe cerrar el programa
            print(f'[detector_palabras] error ignorado: {error!r}')
            self._reiniciar_historial()
            return self._salida()

    def _procesar(self, multi_landmarks, lateralidades, ahora):
        u = self.u
        ahora = time.time() if ahora is None else ahora

        if ahora >= self.tiempo_mostrar_hasta:
            self.palabra_mostrada = self.texto_mostrada = ""
            self.conf_mostrada = 0.0

        if not multi_landmarks:
            if ahora - self._ultimo_visto > u['hueco_max']:
                self._reiniciar_historial()
                self._bloqueada = None
                self.guia_accion = "Muestra tu mano para comenzar"
            return self._salida()

        self._ultimo_visto = ahora
        manos = []
        for i, mano in enumerate(multi_landmarks[:2]):
            lat = lateralidades[i] if lateralidades and i < len(lateralidades) else "Right"
            manos.append(self.extraer_caracteristicas_mano(mano.landmark, lat))
        h = self._asignar(manos, ahora)
        self.buffer.append({'t': ahora, 'h': h})
        while self.buffer and ahora - self.buffer[0]['t'] > u['ventana_max']:
            self.buffer.popleft()

        # Guía para el usuario
        f0 = manos[0]
        if len(manos) == 2:
            self.guia_accion = "Dos manos: apoya una sobre la otra para 'GRACIAS' o 'AYUDA'"
        elif f0['abierta']:
            self.guia_accion = "Mano abierta: ciérrala y ábrela para 'HOLA' | muévela de lado a lado para 'CHAO' | círculos en el pecho para 'POR FAVOR'"
        elif f0['v_activa']:
            self.guia_accion = "Índice y medio: sepáralos y júntalos para 'NO'"
        elif f0['pulgar_arriba']:
            self.guia_accion = "Pulgar arriba sobre la otra mano para 'AYUDA'"
        elif f0['puno']:
            self.guia_accion = "Puño: mueve la muñeca adelante y atrás para 'SÍ'"
        else:
            self.guia_accion = "Mano detectada. Realiza la seña..."

        if ahora < self.cooldown_hasta or len(self.buffer) < 8:
            return self._salida()
        if self.buffer[-1]['t'] - self.buffer[0]['t'] < u['ventana_min']:
            return self._salida()

        disparo = self._clasificar(ahora)
        if self._bloqueada:
            if disparo and disparo[0] == self._bloqueada:
                self._bloq_libre_desde = None      # sigue haciendo la misma seña
                disparo = None
            else:
                self._bloq_libre_desde = self._bloq_libre_desde or ahora
                if ahora - self._bloq_libre_desde >= u['relevo']:
                    self._bloqueada = None

        if disparo:
            if self._cand != disparo[0]:
                self._cand, self._cand_desde = disparo[0], ahora
            self._cand_ultimo = ahora
            if ahora - self._cand_desde < u['confirmacion']:
                return self._salida()
            self.palabra_mostrada, self.texto_mostrada, self.conf_mostrada = disparo
            self.cooldown_hasta = self.tiempo_mostrar_hasta = ahora + u['cooldown']
            self._bloqueada, self._bloq_libre_desde = disparo[0], None
            self._reiniciar_historial()
            return self._salida(disparo)

        if self._cand and ahora - self._cand_ultimo > 0.25:
            self._cand = None
        return self._salida()

    def _clasificar(self, ahora):
        pareja = self._dos_manos(ahora)
        if pareja == "AYUDA":
            return ("AYUDA", "Ayuda", 0.94)
        if pareja == "GRACIAS":
            return ("GRACIAS", "Gracias", 0.94)
        if pareja == "POR FAVOR":
            return ("POR FAVOR", "Por favor", 0.92)

        separadas = self._dos_manos_separadas(ahora)
        if separadas == "¿ESTÁ BIEN?":
            return ("¿ESTÁ BIEN?", "¿Está bien?", 0.92)
        if separadas == "¿QUÉ HORARIO TIENE?":
            return ("¿QUÉ HORARIO TIENE?", "¿Qué horario tiene?", 0.91)
        if separadas == "¿CÓMO TE SIENTES?":
            return ("¿CÓMO TE SIENTES?", "¿Cómo te sientes?", 0.91)
        if separadas == "¿CUÁNTO DINERO NECESITA?":
            return ("¿CUÁNTO DINERO NECESITA?", "¿Cuánto dinero necesita?", 0.90)
        if separadas == "¿QUÉ VA A PAGAR?":
            return ("¿QUÉ VA A PAGAR?", "¿Qué va a pagar?", 0.91)
        if separadas == "ABRIR CUENTA":
            return ("ABRIR CUENTA", "Abrir cuenta", 0.91)
        if separadas == "¿DÓNDE ESTUDIÓ?":
            return ("¿DÓNDE ESTUDIÓ?", "¿Dónde estudió?", 0.90)
        if separadas == "¿QUIÉN ME PUEDE AYUDAR?":
            return ("¿QUIÉN ME PUEDE AYUDAR?", "¿Quién me puede ayudar?", 0.90)
        if separadas == "BANCO":
            return ("BANCO", "Banco", 0.90)
        if separadas == "MUCHO GUSTO":
            return ("MUCHO GUSTO", "Mucho gusto", 0.91)
        if separadas == "MI NOMBRE ES":
            return ("MI NOMBRE ES", "Mi nombre es", 0.91)
        if separadas == "SOY DE ECUADOR":
            return ("SOY DE ECUADOR", "Soy de Ecuador", 0.90)
        if separadas == "ENCANTADO DE CONOCERTE":
            return ("ENCANTADO DE CONOCERTE", "Encantado de conocerte", 0.90)
        if separadas == "SOY ESTUDIANTE":
            return ("SOY ESTUDIANTE", "Soy estudiante", 0.90)
        if separadas == "TENGO VEINTE AÑOS":
            return ("TENGO VEINTE AÑOS", "Tengo veinte años", 0.90)
        if separadas == "VIVO EN RIOBAMBA":
            return ("VIVO EN RIOBAMBA", "Vivo en Riobamba", 0.90)
        if separadas == "ESTUDIO INGENIERÍA":
            return ("ESTUDIO INGENIERÍA", "Estudio ingeniería", 0.90)
        if separadas == "ME GUSTA APRENDER":
            return ("ME GUSTA APRENDER", "Me gusta aprender", 0.90)
        if separadas == "TRABAJO Y ESTUDIO":
            return ("TRABAJO Y ESTUDIO", "Trabajo y estudio", 0.90)
        if separadas == "HABLO LENGUA DE SEÑAS":
            return ("HABLO LENGUA DE SEÑAS", "Hablo lengua de señas", 0.90)
        if separadas == "¿EN QUÉ LE PUEDO AYUDAR?":
            return ("¿EN QUÉ LE PUEDO AYUDAR?", "¿En qué le puedo ayudar?", 0.90)
        if separadas == "BUENOS DÍAS":
            return ("BUENOS DÍAS", "Buenos días", 0.90)

        series = {}
        for fr in self.buffer:
            for s, f in fr['h'].items():
                series.setdefault(s, []).append((fr['t'], f))
        for serie in series.values():
            if self._hola(serie):
                return ("HOLA", "Hola", 0.96)
            if self._no(serie):
                return ("NO", "No", 0.93)
            if self._si(serie):
                return ("SÍ", "Sí", 0.93)
            if self._chao(serie):
                return ("CHAO", "Chao", 0.92)
            if self._por_favor(serie):
                return ("POR FAVOR", "Por favor", 0.92)
        return None