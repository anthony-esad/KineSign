# Protocolo de Pruebas Técnicas y de Usabilidad — KineSign

## 1. Objetivo
Validar el desempeño técnico en tiempo real (exactitud, latencia, tasa de fotogramas y robustez ambiental) y la usabilidad percibida (escala SUS) del sistema **KineSign** para el reconocimiento de la Lengua de Señas Ecuatoriana (LSEC).

## 2. Configuración del Entorno
- **Equipo:** computador portátil convencional sin GPU dedicada (inferencia en CPU).
- **Cámara:** cámara web integrada, resolución 720p a 30 FPS (también compatible con 640×480).
- **Software:** Python, OpenCV, MediaPipe Hands (umbrales de confianza de detección y seguimiento = `0.7`), NumPy, Pyttsx3 y CustomTkinter.
- **Condiciones estándar de laboratorio:** iluminación interior aproximada de **350 lx** y distancia de **0.6 m** entre la mano y la cámara web.

## 3. Vocabulario Evaluado
- **Letras estáticas (23 letras):** subconjunto estático del abecedario LSEC (A–Z y Ñ excluyendo las 4 dinámicas).
- **Letras con movimiento (4 letras):** `J`, `Z`, `Ñ`, `H`.
- **Palabras cotidianas seleccionadas (8 palabras):** *hola*, *gracias*, *por favor*, *ayuda*, *sí*, *no*, *buenos días*, *perdón*.

## 4. Procedimiento de Pruebas Técnicas
1. **Desempeño en condiciones estándar (700 ejecuciones):**
   - 20 repeticiones por cada una de las 27 letras del abecedario (**540 intentos**).
   - 20 repeticiones por cada una de las 8 palabras seleccionadas (**160 intentos**).
   - En cada ejecución se registra si la predicción coincide con la seña esperada, la latencia de clasificación (ms), los FPS y la efectividad de la salida en texto y voz sintetizada (TTS).
2. **Evaluación de factores ambientales (100 señas por condición):**
   - **Iluminación:** baja (`< 100 lx`), adecuada (`300–500 lx`), contraluz intenso (`> 800 lx`).
   - **Distancia:** corta (`0.3 m`), óptima (`0.5–0.8 m`), larga (`1.2 m`).
   - Métricas: porcentaje de detección efectiva de los 21 *landmarks*, exactitud (%) y FPS.

## 5. Procedimiento de Evaluación de Usabilidad (SUS)
1. **Muestra piloto (`n = 10`):**
   - Grupo D — Personas con discapacidad auditiva (`n = 5`, con apoyo de intérprete de LSEC).
   - Grupo O — Personas oyentes (`n = 5`).
2. **Tareas prácticas:** transmitir y recibir un conjunto de mensajes básicos usando KineSign.
3. **Aplicación del cuestionario:** versión adaptada en español de la escala *System Usability Scale* (10 afirmaciones, Likert 1–5; Sevilla-Gonzalez et al., 2020; Brooke, 1996).
4. **Cálculo del puntaje SUS:**
   $$S_i = 2.5 \times \left[ \sum_{k \in \{1,3,5,7,9\}} (x_{ik} - 1) + \sum_{k \in \{2,4,6,8,10\}} (5 - x_{ik}) \right]$$
5. **Análisis estadístico:** media, desviación estándar, mediana, IC 95 %, prueba *t* de una muestra frente a la referencia de 68 puntos y prueba no paramétrica U de Mann-Whitney (α = 0.05) entre grupos.

## 6. Criterios de Aceptación (Hipótesis)
- Exactitud global ≥ **85 %** bajo condiciones adecuadas de iluminación y distancia.
- Latencia media de clasificación < **150 ms** por gesto estabilizado (RNF-02).
- Velocidad de procesamiento ≥ **20 FPS** en equipo estándar (RNF-01).
- Puntaje medio SUS ≥ **68** (estándar de referencia de la industria).
