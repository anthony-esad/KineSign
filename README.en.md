<div align="center">

# 🤟 KineSign

**Computer-vision-based Ecuadorian Sign Language (LSEC) recognition system**

*Capstone Project (Proyecto Integrador) · PAO 2 · Information Technology Engineering*  
*Escuela Superior Politécnica de Chimborazo (ESPOCH) — Morona Santiago Campus · Macas, Ecuador · 2026*

[![Idioma](https://img.shields.io/badge/Idioma-Español-1B365D.svg)](README.md)
[![Language](https://img.shields.io/badge/Language-English-0D9488.svg)](README.en.md)
[![Accuracy](https://img.shields.io/badge/Global%20Accuracy-89.57%25-16A34A.svg)](tests/KineSign_Technical_Tests_EN.xlsx)
[![SUS](https://img.shields.io/badge/Global%20SUS-76.25%20(Good)-0D9488.svg)](surveys/KineSign_SUS_Survey_EN.xlsx)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[🇪🇸 Español](README.md) · [🇺🇸 English](README.en.md)

</div>

---

## 📌 Overview

**KineSign** is a real-time computer vision system designed to improve communication between deaf/hard-of-hearing individuals and hearing people by recognizing **Ecuadorian Sign Language (LSEC)** alphabet letters (**A–Z and Ñ**) and **8 everyday words** using a standard webcam — with no dedicated GPU and no Internet connection required.

The architecture combines **OpenCV** for video capture, **MediaPipe Hands** for extracting 21 anatomical hand landmarks, deterministic **geometric & trajectory rules** for classification (`clasificador.py`), offline Spanish text-to-speech via **Pyttsx3** (`senavoz.py`), and a desktop GUI built with **CustomTkinter**.

> [!NOTE]
> **Current repository status:** Contains the **complete application source code** in [`app/`](app/), the **final official project reports in Spanish and English (PDF)**, bilingual **SUS survey Excel files**, **technical testing files and protocols**, **verifiable CSV datasets**, and a standalone Python verification script.

---

## 👥 Research Team

| Member | Program / Campus |
| :--- | :--- |
| Max Quezada | IT Engineering — ESPOCH Morona Santiago |
| Marilyn Muñoz | IT Engineering — ESPOCH Morona Santiago |
| Gilmar Mashiant | IT Engineering — ESPOCH Morona Santiago |
| Anthony Muzha | IT Engineering — ESPOCH Morona Santiago |

**Integrated courses:** Programming · Research Methodology · English

---

## 📊 Key Results

| Metric | Result | Target / Benchmark | Status |
| :--- | :---: | :---: | :---: |
| Static alphabet letters (23 letters, 460 trials) | **91.52%** (421/460) | ≥ 85% | ✅ Met |
| Dynamic letters (J, Z, Ñ, H; 80 trials) | **83.75%** (67/80) | Baseline | ⚠️ Room to improve |
| Alphabet subtotal (27 letters, 540 trials) | **90.37%** (488/540) | ≥ 85% | ✅ Met |
| Selected everyday words (8 words, 160 trials) | **86.88%** (139/160) | ≥ 85% | ✅ Met |
| **Global accuracy (700 trials)** | **89.57%** (627/700) | ≥ 85% | ✅ **Hypothesis validated** |
| Mean classification latency | **59.2 ms** | < 150 ms | ✅ Met |
| Average processing speed | **26.4 FPS** | ≥ 20 FPS | ✅ Met |
| Text & speech (TTS) output effectiveness | **98.5%** | — | ✅ Strong performance |
| **Overall SUS score (n = 10)** | **76.25** (*Good*) | ≥ 68 | ✅ **Hypothesis validated** |
| Hearing participants SUS (n = 5) | **82.50** (*Excellent*) | ≥ 68 (*p* = 0.049) | ✅ Significant |
| Deaf / hard-of-hearing SUS (n = 5) | **70.00** (*Average*) | ≥ 68 (*p* = 0.321) | ➖ CI includes 68 |
| Between-group comparison (Mann-Whitney U) | **U = 4.0, *p* = 0.093** | α = 0.05 | ➖ Not significant |

*Optimal conditions:* indoor lighting between **300–500 lx** (90.0% accuracy, 99.0% landmark detection) and **0.5–0.8 m** distance from the webcam.

---

## 📂 Repository Structure

```text
KineSign/
├── README.md                                  # Main documentation (Spanish)
├── README.en.md                               # Main documentation (English)
├── LICENSE                                    # MIT License
├── app/                                       # KineSign source code (Python + CustomTkinter)
│   ├── README.md                              # Setup and run instructions
│   ├── main.py                                # Main desktop GUI
│   ├── senavoz.py                             # Core engine & speech synthesis
│   ├── clasificador.py                        # Geometric LSEC sign classifier
│   ├── detector_palabras.py                   # Dynamic word recognition
│   ├── requirements.txt                       # Python dependencies
│   ├── hand_landmarker.task                   # MediaPipe Hands model
│   ├── core/ · config/ · utils/               # Internal modules, settings & utilities
│   └── ASSETS/                                # Alphabet images, videos & assets
├── docs/
│   ├── README.md                              # Reports index (ES / EN)
│   ├── informe_es/
│   │   └── KineSign_Informe_Proyecto_ES.pdf   # Final project report in SPANISH (29 pp.)
│   └── informe_en/
│       └── KineSign_Project_Report_EN.pdf     # Final project report in ENGLISH (26 pp.)
├── surveys/                                   # SUS usability surveys (Excel)
│   ├── README.md
│   ├── KineSign_Encuesta_SUS_ES.xlsx          # SUS data & formulas (Spanish)
│   └── KineSign_SUS_Survey_EN.xlsx            # SUS data & formulas (English)
└── tests/                                     # Technical tests, protocols & verification
    ├── README.md
    ├── KineSign_Pruebas_Tecnicas_ES.xlsx      # Technical test data (Spanish)
    ├── KineSign_Technical_Tests_EN.xlsx       # Technical test data (English)
    ├── verify_results.py                      # Pure-Python stats & totals verifier
    ├── protocols/
    │   ├── protocolo_pruebas_es.md            # Testing protocol (Spanish)
    │   └── testing_protocol_en.md             # Testing protocol (English)
    └── results/
        ├── requerimientos.csv                 # Table 4 (RF-01..RF-05, RNF-01..RNF-04)
        ├── resumen_desempeno.csv              # Table 5 (700 trials)
        ├── condiciones_entorno.csv            # Table 6 (lighting & distance)
        └── sus_respuestas.csv                 # Table 7 (raw responses n = 10)
```

---

## 📄 Featured Files

- **Project report (ES):** [`docs/informe_es/KineSign_Informe_Proyecto_ES.pdf`](docs/informe_es/KineSign_Informe_Proyecto_ES.pdf) — *Final Spanish edition (29 pages).*
- **Project report (EN):** [`docs/informe_en/KineSign_Project_Report_EN.pdf`](docs/informe_en/KineSign_Project_Report_EN.pdf) — *Final English edition (26 pages).*
- **SUS survey Excel workbooks (ES / EN):** [`KineSign_Encuesta_SUS_ES.xlsx`](surveys/KineSign_Encuesta_SUS_ES.xlsx) · [`KineSign_SUS_Survey_EN.xlsx`](surveys/KineSign_SUS_Survey_EN.xlsx) — raw responses (`n = 10`), SUS formula, group summary, and the 10-item questionnaire.
- **Technical test Excel workbooks (ES / EN):** [`KineSign_Pruebas_Tecnicas_ES.xlsx`](tests/KineSign_Pruebas_Tecnicas_ES.xlsx) · [`KineSign_Technical_Tests_EN.xlsx`](tests/KineSign_Technical_Tests_EN.xlsx) — results (Table 5), environment (Table 6), and requirements (Table 4).

---

## ✅ Reproducible Verification

Verify that all CSV files and Excel data match the PDF report mathematically (uses Python's standard library only — no extra packages needed):

```bash
python tests/verify_results.py
```

---

## 🌍 UN SDG Alignment

- **SDG 4:** Quality Education (inclusive LSEC learning support).
- **SDG 9:** Industry, Innovation & Infrastructure (accessible computer vision without specialized hardware).
- **SDG 10:** Reduced Inequalities (lowering everyday communication barriers).

---

## 📌 Roadmap

- [x] Add the final Spanish and English PDF project reports (`docs/informe_es/` and `docs/informe_en/`).
- [x] Update the Appendix B link in both PDFs to `https://github.com/anthony-esad/KineSign.git`.
- [x] Upload the complete application source code into [`app/`](app/).
- [ ] Import the individual 700-trial execution logs once exported alongside the app.
