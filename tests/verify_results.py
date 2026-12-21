#!/usr/bin/env python3
"""
Standalone verification script for KineSign published results.
Checks CSV tables against the exact numbers reported in the ESPOCH PDF report
(Tables 4, 5, 6, 7, and 8). Requires only the Python standard library.
"""

from collections import Counter
import csv
import itertools
import math
from pathlib import Path
import statistics

RESULTS_DIR = Path(__file__).parent / "results"
T_CRIT_95_DF4 = 2.7764451051977987
T_CRIT_95_DF9 = 2.2621571628540993


def sus_score(items: list[int]) -> float:
    return 2.5 * sum((x - 1) if i % 2 == 0 else (5 - x) for i, x in enumerate(items))


def verify_requirements() -> None:
    with (RESULTS_DIR / "requerimientos.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    total = len(rows)
    met = sum(1 for r in rows if r["estado"] == "Cumplido")
    assert total == 9, f"Expected 9 requirements, got {total}"
    assert met == 9, f"Expected 9 met requirements, got {met}"
    print(f"[OK] Requirements (Table 4): {met}/{total} met")


def verify_performance() -> None:
    with (RESULTS_DIR / "resumen_desempeno.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_cat = {r["categoria"]: r for r in rows}

    static = by_cat["Letras estaticas del abecedario (23 letras)"]
    dyn = by_cat["Letras con movimiento (J, Z, Ñ, H)"]
    alpha = by_cat["Subtotal Abecedario (27 letras)"]
    words = by_cat["Palabras seleccionadas (8 palabras)"]
    total = by_cat["Total Global"]

    for r in rows:
        tr, ok, err = int(r["intentos"]), int(r["aciertos"]), int(r["errores"])
        assert tr - ok == err, f"Error mismatch in {r['categoria']}"
        acc = round(100 * ok / tr, 2)
        assert acc == float(r["exactitud_pct"]), f"Accuracy mismatch in {r['categoria']}: {acc} vs {r['exactitud_pct']}"

    assert int(static["intentos"]) + int(dyn["intentos"]) == int(alpha["intentos"]) == 540
    assert int(static["aciertos"]) + int(dyn["aciertos"]) == int(alpha["aciertos"]) == 488
    assert int(alpha["intentos"]) + int(words["intentos"]) == int(total["intentos"]) == 700
    assert int(alpha["aciertos"]) + int(words["aciertos"]) == int(total["aciertos"]) == 627

    alpha_lat = (
        int(static["intentos"]) * float(static["latencia_ms"])
        + int(dyn["intentos"]) * float(dyn["latencia_ms"])
    ) / int(alpha["intentos"])
    total_lat = (
        int(static["intentos"]) * float(static["latencia_ms"])
        + int(dyn["intentos"]) * float(dyn["latencia_ms"])
        + int(words["intentos"]) * float(words["latencia_ms"])
    ) / int(total["intentos"])

    assert round(alpha_lat, 1) == float(alpha["latencia_ms"]), f"Alphabet latency mismatch: {alpha_lat}"
    assert round(total_lat, 1) == float(total["latencia_ms"]), f"Global latency mismatch: {total_lat}"
    assert float(total["exactitud_pct"]) >= 85.0, "Global accuracy below 85% hypothesis target"
    print(f"[OK] Performance (Table 5): {total['aciertos']}/{total['intentos']} = {total['exactitud_pct']}% | latency = {total['latencia_ms']} ms")


def verify_environment() -> None:
    with (RESULTS_DIR / "condiciones_entorno.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6, f"Expected 6 environmental conditions, got {len(rows)}"
    optimal = [r for r in rows if r["condicion"] in ("Adecuada (300-500 lx)", "Optima (0.5-0.8 m)")]
    assert len(optimal) == 2
    for r in optimal:
        assert float(r["landmarks_pct"]) == 99.0
        assert float(r["exactitud_pct"]) == 90.0
        assert float(r["fps"]) == 26.4
    print(f"[OK] Environment (Table 6): {len(rows)} conditions verified (optimal 99.0% landmarks, 90.0% accuracy, 26.4 FPS)")


def mann_whitney_u(g1: list[float], g2: list[float]) -> tuple[float, float, float]:
    combined = [(v, 0) for v in g1] + [(v, 1) for v in g2]
    combined.sort(key=lambda x: x[0])
    ranks = []
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks.append((combined[k][0], combined[k][1], avg_r))
        i = j

    n1, n2 = len(g1), len(g2)
    r1 = sum(rk for _, g, rk in ranks if g == 0)
    r2 = sum(rk for _, g, rk in ranks if g == 1)
    u = min(r1 - n1 * (n1 + 1) / 2.0, r2 - n2 * (n2 + 1) / 2.0)

    # Normal approximation with tie & continuity correction
    vals = [v for v, _, _ in ranks]
    tie_sum = sum(c ** 3 - c for c in Counter(vals).values())
    sigma_u = math.sqrt((n1 * n2 / 12.0) * ((n1 + n2 + 1) - tie_sum / ((n1 + n2) * (n1 + n2 - 1))))
    z_cc = (abs(u - n1 * n2 / 2.0) - 0.5) / sigma_u
    p_asym_cc = math.erfc(abs(z_cc) / math.sqrt(2.0))

    # Exact permutation two-sided p-value
    all_ranks = [rk for _, _, rk in ranks]
    comb_u = [min(sum(all_ranks[k] for k in idx) - n1 * (n1 + 1) / 2.0, n1 * n2 - (sum(all_ranks[k] for k in idx) - n1 * (n1 + 1) / 2.0))
              for idx in itertools.combinations(range(n1 + n2), n1)]
    p_exact = sum(1 for cu in comb_u if cu <= u) / len(comb_u)
    return u, p_asym_cc, p_exact


def verify_sus() -> None:
    with (RESULTS_DIR / "sus_respuestas.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10, f"Expected 10 SUS participants, got {len(rows)}"

    deaf, hearing = [], []
    item_matrix = []
    for r in rows:
        items = [int(r[f"P{k}"]) for k in range(1, 11)]
        item_matrix.append(items)
        calc = sus_score(items)
        assert abs(calc - float(r["SUS"])) < 1e-9, f"SUS mismatch for {r['id']}: {calc} vs {r['SUS']}"
        if r["grupo"] == "Discapacidad auditiva":
            deaf.append(calc)
        else:
            hearing.append(calc)

    # Check item scores (row at bottom of Table 7)
    expected_items = [85.0, 77.5, 77.5, 72.5, 80.0, 75.0, 77.5, 82.5, 70.0, 65.0]
    for k in range(10):
        avg = sum(row[k] for row in item_matrix) / 10.0
        score = (avg - 1.0) * 25.0 if k % 2 == 0 else (5.0 - avg) * 25.0
        assert abs(score - expected_items[k]) < 1e-9, f"Item P{k+1} mismatch: {score} vs {expected_items[k]}"

    d_mean, d_sd = statistics.mean(deaf), statistics.stdev(deaf)
    h_mean, h_sd = statistics.mean(hearing), statistics.stdev(hearing)
    all_scores = deaf + hearing
    g_mean = statistics.mean(all_scores)
    d_t = (d_mean - 68.0) / (d_sd / math.sqrt(len(deaf)))
    h_t = (h_mean - 68.0) / (h_sd / math.sqrt(len(hearing)))
    d_ci = (d_mean - T_CRIT_95_DF4 * d_sd / math.sqrt(5), d_mean + T_CRIT_95_DF4 * d_sd / math.sqrt(5))
    h_ci = (h_mean - T_CRIT_95_DF4 * h_sd / math.sqrt(5), h_mean + T_CRIT_95_DF4 * h_sd / math.sqrt(5))

    assert round(d_mean, 2) == 70.00 and round(d_sd, 2) == 3.95 and round(d_t, 2) == 1.13
    assert round(h_mean, 2) == 82.50 and round(h_sd, 2) == 11.59 and round(h_t, 2) == 2.80
    assert round(d_ci[0], 2) == 65.09 and round(d_ci[1], 2) == 74.91
    assert round(h_ci[0], 2) == 68.11 and round(h_ci[1], 2) == 96.89
    assert round(g_mean, 2) == 76.25

    u, p_asym, p_exact = mann_whitney_u(deaf, hearing)
    assert u == 4.0 and round(p_asym, 3) == 0.093

    print(
        f"[OK] SUS (Tables 7 & 8): Global={g_mean:.2f} | "
        f"Deaf={d_mean:.2f} (SD={d_sd:.2f}, t={d_t:.2f}, 95% CI {d_ci[0]:.2f}-{d_ci[1]:.2f}) | "
        f"Hearing={h_mean:.2f} (SD={h_sd:.2f}, t={h_t:.2f}, 95% CI {h_ci[0]:.2f}-{h_ci[1]:.2f})"
    )
    print(f"[OK] Mann-Whitney U = {u:.1f} | p (asymptotic, cc+ties) = {p_asym:.3f} | p (exact perm.) = {p_exact:.3f}")


if __name__ == "__main__":
    verify_requirements()
    verify_performance()
    verify_environment()
    verify_sus()
    print("\nAll KineSign verification checks passed!")
