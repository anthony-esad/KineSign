"""
SentenceBuilder — Acumulador de palabras detectadas por gestos.
Proyecto SignVoice · ESPOCH Sede Morona Santiago

Problema resuelto:
    El módulo de señas detecta una palabra cada vez que se hace un gesto.
    Sin este componente, la voz pronuncia palabra por palabra (problema original).
    Con SentenceBuilder, las palabras se acumulan y se envían JUNTAS al VoiceManager
    cuando se detecta un "silencio" (sin gestos nuevos) durante N segundos.

Flujo:
    [Gesto: HOLA] ──→  SentenceBuilder.add_word("Hola")
    [Gesto: CÓMO] ──→  SentenceBuilder.add_word("Cómo")
    [Gesto: ESTÁS] ──→ SentenceBuilder.add_word("Estás")
    [silencio 2.5 s] → callback("Hola cómo estás") → VoiceManager.enqueue_text(...)

Características:
  - Temporizador de silencio configurable (default: 2.5 s).
  - Máximo de palabras por oración (anti-overflow).
  - Capitalización automática de la primera palabra.
  - Deduplicación de gestos consecutivos.
  - Thread-safe (puede llamarse desde el bucle de OpenCV).
  - Logging estructurado.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(_h)
    logger.setLevel(logging.DEBUG)


class SentenceBuilder:
    """
    Acumulador de palabras que construye frases completas a partir de gestos
    individuales detectados por el sistema de reconocimiento de señas.

    Parámetros
    ----------
    on_sentence : Callable[[str], None]
        Callback invocado cuando la oración está lista.
        Recibe la frase completa como argumento, ej.: "Hola cómo estás".
    silence_timeout : float
        Segundos de inactividad para considerar terminada la oración. Default: 2.5.
    max_words : int
        Máximo de palabras por oración antes de forzar el envío. Default: 15.
    deduplicate : bool
        Si True, ignora la misma palabra dos veces consecutivas. Default: True.
    auto_capitalize : bool
        Si True, capitaliza la primera letra de la primera palabra. Default: True.
    """

    def __init__(
        self,
        on_sentence: Callable[[str], None],
        silence_timeout: float = 2.5,
        max_words: int = 15,
        deduplicate: bool = True,
        auto_capitalize: bool = True,
    ) -> None:
        if not callable(on_sentence):
            raise TypeError("on_sentence debe ser un callable.")

        self._callback = on_sentence
        self._silence_timeout = silence_timeout
        self._max_words = max_words
        self._deduplicate = deduplicate
        self._auto_capitalize = auto_capitalize

        self._words: List[str] = []
        self._lock = threading.Lock()
        self._last_word_time: float = 0.0
        self._last_word: Optional[str] = None

        # Timer de silencio
        self._timer: Optional[threading.Timer] = None

        logger.info(
            "SentenceBuilder creado (timeout=%.1fs, max_words=%d).",
            silence_timeout, max_words,
        )

    # ── API pública ────────────────────────────────────────────────────────

    def add_word(self, word: str) -> None:
        """
        Agrega una palabra validada a la oración en construcción.

        Llama este método cada vez que el reconocedor de gestos detecta
        un gesto con alta confianza. El temporizador de silencio se reinicia
        con cada llamada.

        Parámetros
        ----------
        word : str
            Palabra o expresión detectada por el gesto (ej.: "Hola").
        """
        word = (word or "").strip()
        if not word:
            return

        with self._lock:
            # Deduplicación: ignorar si es la misma palabra que la anterior
            if self._deduplicate and word == self._last_word:
                logger.debug("Deduplicado: %r", word)
                return

            self._last_word = word
            self._last_word_time = time.monotonic()

            # Capitalizar primera palabra de la oración
            if self._auto_capitalize and len(self._words) == 0:
                word = word.capitalize()

            self._words.append(word)
            logger.info(
                "Palabra añadida: %r | Buffer: %s",
                word, self._words,
            )

            # Enviar automáticamente si se alcanza el máximo
            if len(self._words) >= self._max_words:
                logger.info("Máximo de palabras alcanzado. Enviando oración...")
                self._send_sentence_locked()
                return

        # Reiniciar temporizador de silencio
        self._reset_timer()

    def flush(self) -> None:
        """
        Fuerza el envío de la oración actual sin esperar el silencio.
        Útil al presionar ESC o al cerrar el modo.
        """
        self._cancel_timer()
        with self._lock:
            self._send_sentence_locked()

    def reset(self) -> None:
        """Descarta el buffer actual sin enviar nada."""
        self._cancel_timer()
        with self._lock:
            discarded = list(self._words)
            self._words.clear()
            self._last_word = None
        if discarded:
            logger.info("Buffer descartado: %s", discarded)

    @property
    def current_sentence(self) -> str:
        """Retorna la oración actualmente en construcción (lectura)."""
        with self._lock:
            return " ".join(self._words)

    @property
    def word_count(self) -> int:
        with self._lock:
            return len(self._words)

    # ── Internals ──────────────────────────────────────────────────────────

    def _reset_timer(self) -> None:
        """Cancela el timer anterior y crea uno nuevo."""
        self._cancel_timer()
        self._timer = threading.Timer(
            self._silence_timeout,
            self._on_silence,
        )
        self._timer.daemon = True
        self._timer.start()

    def _cancel_timer(self) -> None:
        if self._timer and self._timer.is_alive():
            self._timer.cancel()
            self._timer = None

    def _on_silence(self) -> None:
        """Callback del timer: silencio detectado → enviar oración."""
        with self._lock:
            if not self._words:
                return
            logger.info(
                "Silencio detectado (%.1f s). Enviando oración...",
                self._silence_timeout,
            )
            self._send_sentence_locked()

    def _send_sentence_locked(self) -> None:
        """
        Ensambla y envía la oración. DEBE llamarse con self._lock adquirido.
        """
        if not self._words:
            return

        sentence = " ".join(self._words)
        self._words.clear()
        self._last_word = None
        logger.info("Oración enviada: %r", sentence)

        # Invocar callback fuera del lock para evitar deadlocks
        def _fire():
            try:
                self._callback(sentence)
            except Exception as exc:
                logger.error("Error en callback de SentenceBuilder: %s", exc)

        t = threading.Thread(target=_fire, daemon=True)
        t.start()
