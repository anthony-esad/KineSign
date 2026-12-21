<div align="center">

# 🤟 KineSign

**Sistema de reconocimiento de Lengua de Señas Ecuatoriana (LSEC) mediante visión por computadora**

*Proyecto Integrador · PAO 2 · Ingeniería en Tecnologías de la Información*  
*Escuela Superior Politécnica de Chimborazo (ESPOCH) — Sede Morona Santiago · Macas, Ecuador · 2026*

[![Idioma](https://img.shields.io/badge/Idioma-Español-1B365D.svg)](README.md)
[![Language](https://img.shields.io/badge/Language-English-0D9488.svg)](README.en.md)
[![Exactitud](https://img.shields.io/badge/Exactitud%20Global-89.57%25-16A34A.svg)](tests/KineSign_Pruebas_Tecnicas_ES.xlsx)
[![SUS](https://img.shields.io/badge/SUS%20Global-76.25%20(Bueno)-0D9488.svg)](surveys/KineSign_Encuesta_SUS_ES.xlsx)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-blue.svg)](LICENSE)

[🇪🇸 Español](README.md) · [🇺🇸 English](README.en.md)

</div>

---

## 📌 Descripción

**KineSign** es un sistema basado en visión por computadora diseñado para mejorar la comunicación entre personas con discapacidad auditiva y personas oyentes mediante el reconocimiento en tiempo real de letras del abecedario (**A–Z y Ñ**) y **8 palabras cotidianas** de la Lengua de Señas Ecuatoriana (LSEC), usando únicamente una cámara web convencional y sin necesidad de GPU dedicada ni conexión a Internet.

El enfoque combina **OpenCV** para captura de video, **MediaPipe Hands** para la extracción de los 21 *landmarks* anatómicos por mano, reglas **geométricas y de trayectoria** para la clasificación (`clasificador.py`), síntesis de voz local en español con **Pyttsx3** (`senavoz.py`) y una interfaz gráfica en **CustomTkinter**.

> [!NOTE]
> **Estado actual del repositorio:** Contiene el **código fuente completo de la aplicación** en [`app/`](app/), los **informes oficiales finales en español e inglés (PDF)**, las **encuestas SUS en Excel** (en español e inglés), los **archivos de pruebas técnicas y protocolos**, los **datos CSV verificables** y el script de verificación estadística.

---

## 👥 Equipo de Investigación

| Integrante | Carrera / Sede |
| :--- | :--- |
| Max Quezada | Ingeniería en TI — ESPOCH Sede Morona Santiago |
| Marilyn Muñoz | Ingeniería en TI — ESPOCH Sede Morona Santiago |
| Gilmar Mashiant | Ingeniería en TI — ESPOCH Sede Morona Santiago |
| Anthony Muzha | Ingeniería en TI — ESPOCH Sede Morona Santiago |

**Asignaturas integradas:** Programación · Metodología de la Investigación · Inglés

---

## 📊 Resultados Principales

| Métrica | Resultado | Meta / Referencia | Estado |
| :--- | :---: | :---: | :---: |
| Exactitud en letras estáticas (23 letras, 460 intentos) | **91.52 %** (421/460) | ≥ 85 % | ✅ Cumplido |
| Exactitud en letras con movimiento (J, Z, Ñ, H; 80 intentos) | **83.75 %** (67/80) | Referencia | ⚠️ Mejorable |
| Subtotal abecedario (27 letras, 540 intentos) | **90.37 %** (488/540) | ≥ 85 % | ✅ Cumplido |
| Exactitud en palabras seleccionadas (8 palabras, 160 intentos) | **86.88 %** (139/160) | ≥ 85 % | ✅ Cumplido |
| **Exactitud global (700 ejecuciones)** | **89.57 %** (627/700) | ≥ 85 % | ✅ **Hipótesis validada** |
| Latencia media de clasificación | **59.2 ms** | < 150 ms | ✅ Cumplido |
| Velocidad promedio de procesamiento | **26.4 FPS** | ≥ 20 FPS | ✅ Cumplido |
| Efectividad salida texto y voz (TTS) | **98.5 %** | — | ✅ Alto desempeño |
| **SUS global (n = 10)** | **76.25** (*Bueno*) | ≥ 68 | ✅ **Hipótesis validada** |
| SUS personas oyentes (n = 5) | **82.50** (*Excelente*) | ≥ 68 (*p* = 0.049) | ✅ Significativo |
| SUS personas con discapacidad auditiva (n = 5) | **70.00** (*Promedio*) | ≥ 68 (*p* = 0.321) | ➖ Incluye 68 |
| Comparación entre grupos (U de Mann-Whitney) | **U = 4.0, *p* = 0.093** | α = 0.05 | ➖ No significativo |

*Condiciones óptimas:* iluminación interior entre **300–500 lx** (90.0 % exactitud, 99.0 % *landmarks*) y distancia de **0.5–0.8 m** respecto a la cámara.

---

## 📂 Estructura del Repositorio

```text
KineSign/
├── README.md                                  # Documentación principal (Español)
├── README.en.md                               # Main documentation (English)
├── LICENSE                                    # Licencia MIT
├── app/                                       # Código fuente de KineSign (Python + CustomTkinter)
│   ├── README.md                              # Instrucciones de instalación y ejecución
│   ├── main.py                                # Interfaz gráfica principal
│   ├── senavoz.py                             # Motor principal y síntesis de voz
│   ├── clasificador.py                        # Clasificador geométrico de señas (LSEC)
│   ├── detector_palabras.py                   # Detección de palabras con movimiento
│   ├── requirements.txt                       # Dependencias de Python
│   ├── hand_landmarker.task                   # Modelo MediaPipe Hands
│   ├── core/ · config/ · utils/               # Módulos internos, ajustes y utilidades
│   └── ASSETS/                                # Imágenes del abecedario, videos y recursos
├── docs/
│   ├── README.md                              # Índice de informes (ES / EN)
│   ├── informe_es/
│   │   └── KineSign_Informe_Proyecto_ES.pdf   # Informe final en ESPAÑOL (29 págs.)
│   └── informe_en/
│       └── KineSign_Project_Report_EN.pdf     # Final report in ENGLISH (26 pp.)
├── surveys/                                   # Encuestas SUS en Excel
│   ├── README.md
│   ├── KineSign_Encuesta_SUS_ES.xlsx          # Datos y fórmulas SUS (Español)
│   └── KineSign_SUS_Survey_EN.xlsx            # SUS data & formulas (English)
└── tests/                                     # Pruebas técnicas, protocolos y verificación
    ├── README.md
    ├── KineSign_Pruebas_Tecnicas_ES.xlsx      # Datos de pruebas técnicas (Español)
    ├── KineSign_Technical_Tests_EN.xlsx       # Technical test data (English)
    ├── verify_results.py                      # Script Python que verifica cálculos vs. PDF
    ├── protocols/
    │   ├── protocolo_pruebas_es.md            # Protocolo de pruebas (Español)
    │   └── testing_protocol_en.md             # Testing protocol (English)
    └── results/
        ├── requerimientos.csv                 # Tabla 4 (RF-01..RF-05, RNF-01..RNF-04)
        ├── resumen_desempeno.csv              # Tabla 5 (700 ejecuciones)
        ├── condiciones_entorno.csv            # Tabla 6 (iluminación y distancia)
        └── sus_respuestas.csv                 # Tabla 7 (respuestas individuales n = 10)
```

---

## 📄 Documentos y Archivos Destacados

- **Informe del proyecto (ES):** [`docs/informe_es/KineSign_Informe_Proyecto_ES.pdf`](docs/informe_es/KineSign_Informe_Proyecto_ES.pdf) — *Versión final en español (29 páginas).*
- **Informe del proyecto (EN):** [`docs/informe_en/KineSign_Project_Report_EN.pdf`](docs/informe_en/KineSign_Project_Report_EN.pdf) — *Final English version (26 pages).*
- **Encuesta SUS en Excel (ES / EN):** [`KineSign_Encuesta_SUS_ES.xlsx`](surveys/KineSign_Encuesta_SUS_ES.xlsx) · [`KineSign_SUS_Survey_EN.xlsx`](surveys/KineSign_SUS_Survey_EN.xlsx) — respuestas originales (`n = 10`), cálculo SUS, resumen por grupo y lista de preguntas.
- **Pruebas técnicas en Excel (ES / EN):** [`KineSign_Pruebas_Tecnicas_ES.xlsx`](tests/KineSign_Pruebas_Tecnicas_ES.xlsx) · [`KineSign_Technical_Tests_EN.xlsx`](tests/KineSign_Technical_Tests_EN.xlsx) — resultados (Tabla 5), entorno (Tabla 6) y requerimientos (Tabla 4).

---

## ✅ Verificación Reproducible

Puedes comprobar matemáticamente que todas las métricas de los CSV y los libros Excel coinciden con el informe PDF ejecutando (solo requiere Python estándar, sin librerías externas):

```bash
python tests/verify_results.py
```

---

## 🌍 Alineación con los ODS

- **ODS 4:** Educación de calidad (aprendizaje inclusivo de la LSEC).
- **ODS 9:** Industria, innovación e infraestructura (visión artificial accesible sin hardware especializado).
- **ODS 10:** Reducción de las desigualdades (disminución de barreras comunicativas).

---

## 📌 Próximos Pasos

- [x] Agregar la versión final en español e inglés del informe PDF (`docs/informe_es/` y `docs/informe_en/`).
- [x] Actualizar el enlace del Anexo B en ambos PDFs con `https://github.com/anthony-esad/KineSign.git`.
- [x] Subir el código fuente completo de la aplicación en [`app/`](app/).
- [ ] Importar los registros (*logs*) individuales de las 700 pruebas cuando se exporten desde la aplicación.
