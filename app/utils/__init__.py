"""Módulo de utilidades: Síntesis de voz, captura de video y gráficos."""
from .tts_engine import TTSEngine, get_tts_engine
from .voice_manager import VoiceManager, get_voice_manager
from .voice_manager_pro import VoiceManagerPro, get_voice_manager_pro
from .camera import CameraCapture
from .drawing import (
    poner_letra,
    dibujar_caja_mano,
    dibujar_panel_superior,
    dibujar_historial,
    superponer_rectangulo_alfa
)
