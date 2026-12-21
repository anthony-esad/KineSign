"""Módulo central de visión por computador, reconocimiento de gestos, pizarra virtual y juegos."""
from .hand_tracker import HandTracker
from .classifier import ClasificadorLetras, EstabilizadorLetra
from .word_recognizer import ReconocedorPalabras
from .whiteboard import ejecutar_pizarra_virtual
