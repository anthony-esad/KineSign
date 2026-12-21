# Technical & Usability Testing Protocol — KineSign

## 1. Objective
Validate the real-time technical performance (accuracy, latency, frame rate, and environmental robustness) and perceived usability (SUS scale) of **KineSign** for recognizing Ecuadorian Sign Language (LSEC).

## 2. Test Environment Setup
- **Hardware:** conventional laptop without a dedicated GPU (CPU inference).
- **Camera:** built-in webcam, 720p at 30 FPS (also supports 640×480).
- **Software:** Python, OpenCV, MediaPipe Hands (detection & tracking confidence thresholds = `0.7`), NumPy, Pyttsx3, and CustomTkinter.
- **Standard laboratory conditions:** indoor lighting ≈ **350 lx** and hand-to-camera distance of **0.6 m**.

## 3. Evaluated Vocabulary
- **Static letters (23 letters):** static subset of the LSEC alphabet (A–Z and Ñ excluding the 4 dynamic letters).
- **Dynamic letters (4 letters):** `J`, `Z`, `Ñ`, `H`.
- **Selected everyday words (8 words):** *hola*, *gracias*, *por favor*, *ayuda*, *sí*, *no*, *buenos días*, *perdón*.

## 4. Technical Testing Procedure
1. **Standard-condition trials (700 executions):**
   - 20 repetitions for each of the 27 alphabet letters (**540 trials**).
   - 20 repetitions for each of the 8 selected words (**160 trials**).
   - Record correct/incorrect classification, latency (ms), FPS, and text/speech (TTS) output effectiveness.
2. **Environmental variation tests (100 signs per condition):**
   - **Lighting:** low (`< 100 lx`), adequate (`300–500 lx`), strong backlight (`> 800 lx`).
   - **Distance:** short (`0.3 m`), optimal (`0.5–0.8 m`), long (`1.2 m`).
   - Metrics: effective detection of the 21 hand landmarks (%), accuracy (%), and FPS.

## 5. Usability Evaluation Procedure (SUS)
1. **Pilot sample (`n = 10`):**
   - Group D — Deaf / hard-of-hearing participants (`n = 5`, with LSEC interpreter support).
   - Group O — Hearing participants (`n = 5`).
2. **Hands-on tasks:** send and receive a set of basic messages using KineSign.
3. **Questionnaire:** Spanish-validated adaptation of the *System Usability Scale* (10 statements, 1–5 Likert; Sevilla-Gonzalez et al., 2020; Brooke, 1996).
4. **SUS scoring formula:**
   $$S_i = 2.5 \times \left[ \sum_{k \in \{1,3,5,7,9\}} (x_{ik} - 1) + \sum_{k \in \{2,4,6,8,10\}} (5 - x_{ik}) \right]$$
5. **Statistical analysis:** mean, SD, median, 95% CI, one-sample *t*-test against the industry benchmark of 68, and non-parametric Mann-Whitney U test (α = 0.05) comparing groups.

## 6. Acceptance Criteria (Hypothesis)
- Global recognition accuracy ≥ **85%** under proper lighting and distance.
- Mean classification latency < **150 ms** per stabilized gesture (RNF-02).
- Processing rate ≥ **20 FPS** on standard hardware (RNF-01).
- Mean SUS score ≥ **68** (industry usability benchmark).
