# 🧪 Pruebas Técnicas y Validación / Technical Tests & Validation

## 🇪🇸 Español
Esta carpeta reúne toda la documentación de validación técnica de **KineSign**:

- [`KineSign_Pruebas_Tecnicas_ES.xlsx`](KineSign_Pruebas_Tecnicas_ES.xlsx) — Libro Excel en **español** con requerimientos (Tabla 4), exactitud y latencia (Tabla 5), iluminación y distancia (Tabla 6), pares de confusión (`M–N`, `U–V`, `A–S`), gráficos y plantilla para importar *logs*.
- [`KineSign_Technical_Tests_EN.xlsx`](KineSign_Technical_Tests_EN.xlsx) — Libro Excel en **inglés**.
- [`protocols/protocolo_pruebas_es.md`](protocols/protocolo_pruebas_es.md) — Protocolo de pruebas (ES).
- [`protocols/testing_protocol_en.md`](protocols/testing_protocol_en.md) — Testing protocol (EN).
- [`results/`](results/) — Datos tabulares en CSV para análisis reproducible:
  - `requerimientos.csv`
  - `resumen_desempeno.csv`
  - `condiciones_entorno.csv`
  - `sus_respuestas.csv`
- [`verify_results.py`](verify_results.py) — Script de verificación independiente (`python tests/verify_results.py`).

> [!IMPORTANT]
> **Transparencia de datos:** Los archivos CSV y Excel reflejan exactamente las cifras reportadas en el informe PDF oficial (Tablas 4–8). No se han fabricado registros individuales ficticios para las 700 repeticiones; la pestaña **Plantilla_Registros / Trial_Log_Template** está lista para cargar los *logs* reales cuando se exporten desde la aplicación.

## 🇺🇸 English
This folder contains all technical validation artifacts for **KineSign**:

- [`KineSign_Pruebas_Tecnicas_ES.xlsx`](KineSign_Pruebas_Tecnicas_ES.xlsx) — **Spanish** Excel workbook.
- [`KineSign_Technical_Tests_EN.xlsx`](KineSign_Technical_Tests_EN.xlsx) — **English** Excel workbook with Requirements (Table 4), Accuracy & Latency (Table 5), Environment tests (Table 6), Confusion pairs (`M–N`, `U–V`, `A–S`), charts, and a raw log template.
- [`protocols/`](protocols/) — Bilingual testing protocols (ES / EN).
- [`results/`](results/) — Reproducible CSV exports matching Tables 4–7.
- [`verify_results.py`](verify_results.py) — Pure-Python verification script (`python tests/verify_results.py`).
