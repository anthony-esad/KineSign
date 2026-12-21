# 💻 Aplicación KineSign / KineSign App

## 🇪🇸 Español
Código fuente completo de **KineSign** (Python + OpenCV + MediaPipe Hands + NumPy + Pyttsx3 + CustomTkinter).

### Instalación y ejecución

Se recomienda **Python 3.10, 3.11 o 3.12**.

```bash
cd app
pip install -r requirements.txt
python main.py
```

*(En `camara.txt` puedes cambiar `0` por el índice de otra cámara o una URL IP si usas el celular como cámara.)*

### Archivos principales
- `main.py` — Interfaz gráfica principal en CustomTkinter.
- `senavoz.py` — Motor principal (estabilidad temporal, traducción, voz y módulos).
- `clasificador.py` — Reglas geométricas para clasificación de señas (LSEC).
- `detector_palabras.py` — Detección de palabras con movimiento.
- `manos_robustas.py` / `yolo_manos.py` — Utilidades de seguimiento y detección.
- `intro_splash.py` / `voz.py` — Pantalla inicial y síntesis de voz.
- `core/` — Módulos internos (`vision_engine.py`, `classifier.py`, `hand_tracker.py`, `word_recognizer.py`, `sentence_builder.py`, `whiteboard.py`, `ar_filters.py`, `geometry3d.py`, `modes.py`, `games/`).
- `config/` — Configuración y definiciones (`settings.py`, `gestures.py`).
- `utils/` — Utilidades (`camera.py`, `drawing.py`, `tts_engine.py`, `voice_manager.py`, `voice_manager_pro.py`).
- `ASSETS/` — Imágenes del abecedario, videos de señas y recursos gráficos.
- `hand_landmarker.task` — Modelo preentrenado oficial de MediaPipe Hands.
- `prueba_manos_robustas.py` / `prueba_sintetica.py` — Scripts de prueba locales.

## 🇺🇸 English
Complete source code for **KineSign** (Python + OpenCV + MediaPipe Hands + NumPy + Pyttsx3 + CustomTkinter).

### Installation & Run

**Python 3.10, 3.11, or 3.12** is recommended.

```bash
cd app
pip install -r requirements.txt
python main.py
```

*(Edit `camara.txt` to switch from webcam `0` to another camera index or IP stream URL.)*

### Key files
- `main.py` — Main CustomTkinter desktop GUI.
- `senavoz.py` — Core engine (temporal stability, translation, TTS, and modules).
- `clasificador.py` — Geometric rule-based LSEC sign classifier.
- `detector_palabras.py` — Dynamic word recognition module.
- `manos_robustas.py` / `yolo_manos.py` — Hand tracking/detection helpers.
- `intro_splash.py` / `voz.py` — Splash intro and speech synthesis helpers.
- `core/`, `config/`, `utils/` — Internal modules, settings, and utilities.
- `ASSETS/` — Alphabet reference images, sign videos, and icons.
- `hand_landmarker.task` — Official pre-trained MediaPipe Hands model.
- `prueba_manos_robustas.py` / `prueba_sintetica.py` — Local test scripts.
