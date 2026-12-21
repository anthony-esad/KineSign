"""
voz.py - Voz de SIGNA con pyttsx3.
Reproducción de voz en segundo plano sin bloquear la interfaz.
"""

import queue
import threading
import traceback

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

try:
    import pythoncom
except ImportError:
    pythoncom = None


NOMBRES_LETRAS = {
    "A": "a", "B": "Be", "C": "Ce ", "D": "de ", "E": "e ",
    "F": "efe", "G": "ge", "H": "hache", "I": "i",
    "J": "jota", "K": "ka", "L": "ele", "M": "eme",
    "N": "ene", "Ñ": "eñe", "O": "o", "P": "pe",
    "Q": "cu", "R": "erre", "S": "ese", "T": "te",
    "U": "u", "V": "uve", "W": "uve doble",
    "X": "equis", "Y": "i griega", "Z": "zeta",
}

_VOCES_ES = (
    "raul", "sabina", "helena", "laura", "pablo", "dalia", "jorge"
)

_VOCES_EN = (
    "zira", "david", "mark", "hazel", "susan", "george", "aria", "jenny", "guy"
)

_PISTAS_ES = (
    "spanish", "español", "espanol", "es-es",
    "es-mx", "es_", "mexico", "spain"
)

_PISTAS_EN = (
    "english", "en-us", "en-gb", "en_us", "en_gb", "en-", "en_",
    "united states", "united kingdom"
)


def texto_letra(letra, idioma="es"):
    """Devuelve el nombre hablado de una letra según el idioma."""
    letra = str(letra).upper()
    if str(idioma).lower().startswith("en"):
        return f"{letra}."
    return NOMBRES_LETRAS.get(letra, letra) + "."


def _iniciar_com():
    """Inicializa COM en Windows, si está disponible."""
    if pythoncom is not None:
        try:
            pythoncom.CoInitialize()
        except Exception:
            pass


class Voz:
    """Gestiona la voz mediante una cola y un único hilo."""

    def __init__(self, velocidad=135, volumen=1.0):
        self.velocidad = velocidad
        self.volumen = volumen
        self._cola = queue.Queue()
        self._voces_por_idioma = {}
        self._voces_buscadas = False
        self._motor_actual = None
        self._aviso_mostrado = False

        self._hilo = threading.Thread(
            target=self._trabajar,
            daemon=True
        )
        self._hilo.start()

    @staticmethod
    def _normalizar_idioma(idioma):
        idm = str(idioma or "es").lower().strip()
        if idm.startswith("en"):
            return "en"
        if idm in ("kichwa", "quichua", "quechua", "qu"):
            return "kichwa"
        if idm in ("shuar", "jiv"):
            return "shuar"
        return "es"

    @staticmethod
    def _adaptar_fonetica(texto, idioma):
        """Adapta grafías de Kichwa/Shuar para una pronunciación más fiel en voces SAPI5."""
        if idioma not in ("kichwa", "shuar"):
            return texto
        t = str(texto)
        # 'w' suena como 'hu'/'u' suave antes de vocal (ej. yanapaway -> yanapahuai)
        t = t.replace("wa", "hua").replace("we", "hue").replace("wi", "hui").replace("wu", "hu")
        t = t.replace("Wa", "Hua").replace("We", "Hue").replace("Wi", "Hui")
        # 'y' final o antes de consonante suena como 'i' (ej. yanapay -> yanapai)
        palabras = []
        for p in t.split(" "):
            if len(p) > 1 and p.endswith(("y", "Y")):
                p = p[:-1] + "i"
            palabras.append(p)
        return " ".join(palabras)

    def hablar(self, texto, reemplazar=False, idioma="es"):
        """Agrega un texto a la cola sin bloquear la interfaz.

        Con reemplazar=True se descartan los textos que aún no empezaron
        a sonar (útil para letras que cambian rápido); lo que ya está
        sonando termina con normalidad.
        """
        if pyttsx3 is None:
            if not self._aviso_mostrado:
                print("Error: instala pyttsx3 con pip install pyttsx3")
                self._aviso_mostrado = True
            return

        if not texto:
            return

        if reemplazar:
            self._vaciar_cola()

        self._cola.put((str(texto), self._normalizar_idioma(idioma)))

    def hablar_letra(self, letra, reemplazar=True, idioma="es"):
        """Dice el nombre de una letra en el idioma indicado."""
        idm = self._normalizar_idioma(idioma)
        self.hablar(texto_letra(letra, idioma=idm), reemplazar=reemplazar, idioma=idm)

    def decir(self, texto, idioma="es"):
        """Alias para mantener compatibilidad con otros módulos."""
        self.hablar(texto, idioma=idioma)

    def _vaciar_cola(self):
        """Quita todo lo pendiente sin tocar la voz que está sonando."""
        while True:
            try:
                self._cola.get_nowait()
            except queue.Empty:
                break

    def detener(self):
        """Detiene la voz actual y limpia los textos pendientes."""
        self._vaciar_cola()

        if self._motor_actual is not None:
            try:
                self._motor_actual.stop()
            except Exception:
                pass

    def cerrar(self):
        """Detiene la voz y finaliza el hilo de trabajo."""
        self.detener()
        self._cola.put(None)

    def _buscar_voces(self, motor):
        """Indexa las mejores voces instaladas para español e inglés."""
        self._voces_buscadas = True

        try:
            voces = motor.getProperty("voices") or []
        except Exception:
            return

        candidatas_es = []
        candidatas_en = []

        for voz in voces:
            datos = (
                f"{getattr(voz, 'name', '')} "
                f"{getattr(voz, 'id', '')} "
                f"{getattr(voz, 'languages', '')}"
            ).lower()

            if any(pista in datos for pista in _PISTAS_ES):
                prioridad = next(
                    (i for i, nombre in enumerate(_VOCES_ES) if nombre in datos),
                    99,
                )
                candidatas_es.append((prioridad, voz.id))

            if any(pista in datos for pista in _PISTAS_EN):
                prioridad = next(
                    (i for i, nombre in enumerate(_VOCES_EN) if nombre in datos),
                    99,
                )
                candidatas_en.append((prioridad, voz.id))

        if candidatas_es:
            self._voces_por_idioma["es"] = sorted(candidatas_es)[0][1]
        if candidatas_en:
            self._voces_por_idioma["en"] = sorted(candidatas_en)[0][1]

    def _decir(self, texto, idioma="es"):
        """Reproduce el texto usando la voz nativa del idioma solicitado."""
        motor = pyttsx3.init()
        self._motor_actual = motor

        try:
            if not self._voces_buscadas:
                self._buscar_voces(motor)

            voz_id = self._voces_por_idioma.get(idioma) or self._voces_por_idioma.get("es")
            if voz_id:
                motor.setProperty("voice", voz_id)

            texto_hablar = self._adaptar_fonetica(texto, idioma)
            rate = int(self.velocidad)
            if idioma == "en":
                rate = max(125, rate - 5)    # dicción más clara en inglés
            elif idioma in ("kichwa", "shuar"):
                rate = max(115, rate - 18)   # articulación más pausada en Kichwa / Shuar
            motor.setProperty("rate", rate)
            motor.setProperty(
                "volume",
                max(0.0, min(1.0, float(self.volumen)))
            )

            motor.say(texto_hablar)
            motor.runAndWait()

        finally:
            self._motor_actual = None
            try:
                motor.stop()
            except Exception:
                pass

    def _trabajar(self):
        """Procesa la cola en segundo plano."""
        _iniciar_com()

        while True:
            item = self._cola.get()

            if item is None:
                break

            try:
                if isinstance(item, tuple):
                    texto, idioma = item
                else:
                    texto, idioma = item, "es"
                self._decir(texto, idioma=idioma)
            except Exception:
                traceback.print_exc()


_instancia = None
_candado = threading.Lock()


def obtener_voz():
    """Devuelve una instancia compartida de Voz."""
    global _instancia

    with _candado:
        if _instancia is None:
            _instancia = Voz()

        return _instancia

def cerrar_voz():
    """Cierra la voz compartida (úsala al cerrar la aplicación)."""
    global _instancia

    with _candado:
        if _instancia is not None:
            _instancia.cerrar()
            _instancia = None