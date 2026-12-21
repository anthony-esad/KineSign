"""
Motor TTS unificado (adaptador de compatibilidad).

Antes existían DOS motores de voz independientes (TTSEngine con un engine pyttsx3
reutilizado y VoiceManager con engine-por-pronunciación). Ambos llamaban a pyttsx3.init()
desde hilos distintos y el primero acumulaba estado corrupto de SAPI5 → la voz "moría".

Ahora TTSEngine conserva su API pública (speak / toggle / set_enabled / is_enabled / stop)
pero delega TODO en el VoiceManager singleton (hilo worker + cola + watchdog +
engine-por-pronunciación). El bucle de OpenCV solo encola texto: nunca espera al audio.
"""

from __future__ import annotations

import threading
from typing import Optional

from config.settings import TTS_DEFAULT_ENABLED, TTS_SPEECH_RATE, TTS_VOLUME
from utils.voice_manager import VoiceManager, get_voice_manager


class TTSEngine:
    """Singleton fino sobre VoiceManager, compatible con el código existente."""

    _instance: Optional["TTSEngine"] = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._vm = get_voice_manager(rate=TTS_SPEECH_RATE, volume=TTS_VOLUME,
                                             auto_start=True)
                inst._vm.set_enabled(TTS_DEFAULT_ENABLED)
                cls._instance = inst
            return cls._instance

    @property
    def vm(self) -> VoiceManager:
        return self._vm

    def speak(self, text: str, cooldown: float = 1.5, priority: bool = False) -> bool:
        """
        Encola texto sin bloquear.
        priority=True → descarta lo pendiente (la letra/frase más reciente manda).
        cooldown      → segundos mínimos antes de repetir exactamente el mismo texto.
        """
        return self._vm.enqueue_text(text, priority=0 if priority else 10, cooldown=cooldown)

    def toggle(self) -> bool:
        return self._vm.toggle()

    def set_enabled(self, status: bool) -> None:
        self._vm.set_enabled(status)

    def is_enabled(self) -> bool:
        return self._vm.is_enabled()

    def stop(self) -> None:
        self._vm.stop()


def get_tts_engine() -> TTSEngine:
    """Devuelve la instancia única del motor de voz."""
    return TTSEngine()
