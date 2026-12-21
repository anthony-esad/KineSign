"""
Funciones de renderizado gráfico, dibujo de texto con caracteres especiales (Ñ),
paneles transparentes y cajas delimitadoras en OpenCV.
"""

import cv2
import numpy as np
from typing import Tuple, List


def poner_letra(img: np.ndarray, letra: str, org: Tuple[int, int], escala: float, color: Tuple[int, int, int], grosor: int):
    """
    Dibuja texto en OpenCV soportando el caracter 'Ñ' mediante tilde manual.
    """
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    base = "N" if letra == "Ñ" else letra
    cv2.putText(img, base, org, fuente, escala, color, grosor, cv2.LINE_AA)
    if letra == "Ñ":
        (_, th), _ = cv2.getTextSize(base, fuente, escala, grosor)
        tilde_pos = (org[0], int(org[1] - th * 0.8))
        cv2.putText(img, "~", tilde_pos, fuente, escala, color, grosor, cv2.LINE_AA)


def superponer_rectangulo_alfa(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                              color: Tuple[int, int, int] = (24, 24, 27), alpha: float = 0.75):
    """Dibuja un rectángulo con transparencia en la imagen sin alterar el resto."""
    h, w, _ = img.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return

    sub_img = img[y1:y2, x1:x2]
    rect = np.full_like(sub_img, color, dtype=np.uint8)
    res = cv2.addWeighted(sub_img, 1.0 - alpha, rect, alpha, 0)
    img[y1:y2, x1:x2] = res


def dibujar_caja_mano(image: np.ndarray, hand_landmarks, color=(0, 220, 100), grosor=2, padding=20):
    """Calcula y dibuja una caja delimitadora elegante alrededor de la mano."""
    h, w, _ = image.shape
    x_coords = [int(lm.x * w) for lm in hand_landmarks.landmark]
    y_coords = [int(lm.y * h) for lm in hand_landmarks.landmark]

    x_min = max(0, min(x_coords) - padding)
    y_min = max(0, min(y_coords) - padding)
    x_max = min(w, max(x_coords) + padding)
    y_max = min(h, max(y_coords) + padding)

    # Esquinas estilizadas
    line_len = int(min(x_max - x_min, y_max - y_min) * 0.25)
    # Borde suave
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (50, 50, 50), 1)

    # Esquinas resaltadas
    cv2.line(image, (x_min, y_min), (x_min + line_len, y_min), color, grosor)
    cv2.line(image, (x_min, y_min), (x_min, y_min + line_len), color, grosor)

    cv2.line(image, (x_max, y_min), (x_max - line_len, y_min), color, grosor)
    cv2.line(image, (x_max, y_min), (x_max, y_min + line_len), color, grosor)

    cv2.line(image, (x_min, y_max), (x_min + line_len, y_max), color, grosor)
    cv2.line(image, (x_min, y_max), (x_min, y_max - line_len), color, grosor)

    cv2.line(image, (x_max, y_max), (x_max - line_len, y_max), color, grosor)
    cv2.line(image, (x_max, y_max), (x_max, y_max - line_len), color, grosor)


def dibujar_panel_superior(image: np.ndarray, titulo: str, voz_activa: bool, fps: float = 0.0):
    """Renderiza el HUD superior translúcido moderno."""
    h, w, _ = image.shape
    superponer_rectangulo_alfa(image, 0, 0, w, 75, color=(20, 20, 25), alpha=0.85)

    # Título del modo
    cv2.putText(image, titulo, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 180, 216), 2, cv2.LINE_AA)

    # Estado de la voz
    txt_voz = "Voz: ON" if voz_activa else "Voz: OFF"
    color_voz = (0, 220, 100) if voz_activa else (120, 120, 130)
    cv2.putText(image, txt_voz, (w - 240, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_voz, 2, cv2.LINE_AA)

    # Indicador de FPS
    if fps > 0:
        cv2.putText(image, f"{int(fps)} FPS", (w - 110, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)


def dibujar_historial(image: np.ndarray, historial: List[str]):
    """Renderiza el panel inferior de historial de oraciones o señas reconocidas."""
    h, w, _ = image.shape
    superponer_rectangulo_alfa(image, 0, h - 145, w, h, color=(20, 20, 25), alpha=0.85)
    cv2.putText(image, "Historial de detecciones:", (20, h - 118),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 170), 1, cv2.LINE_AA)

    for i, linea in enumerate(list(historial)[:5]):
        cv2.putText(image, linea, (25, h - 90 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)

    cv2.putText(image, "V = Activar/Desactivar Voz | C = Limpiar Historial | ESC = Volver al Menu",
                (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 130, 140), 1, cv2.LINE_AA)
