"""Calibrează pragurile de abținere (tau_sim, tau_bm25, tau_rerank) pe split-ul dev.

Rol:
    Pragurile porților de abținere nu se aleg „după ochi”, ci din date, pe întrebările de
    dezvoltare (split „dev”), separate de cele de test, ca rezultatele finale să fie corecte.

Pași:
    1. Rulează profilul `proposed_no_gates` (retrieval + reranking, fără porți) și înregistrează,
       pentru fiecare întrebare, scorurile maxime (vector, BM25, rerank) și decizia LLM-ului.
    2. Simulează offline porțile 1-2 pentru toate combinațiile dintr-o grilă de praguri:
         abținere = (sim < tau_sim și bm25 < tau_bm25) sau rerank < tau_rerank sau LLM-ul a refuzat
    3. Alege combinația care maximizează F1-ul abținerii (clasa pozitivă = întrebare fără răspuns),
       cu condiția ca rata abținerilor greșite pe întrebările cu răspuns să nu depășească limita.
    4. Salvează pragurile în `data/index/thresholds.json`; pipeline-ul le preia automat.

Utilizare:
    python scripts/calibrate.py [--split dev] [--max-false-abstention 0.10]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

# Permite importul pachetului `rag` din folderul src/ și afișarea diacriticelor în consola Windows
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rag import evaluation as ev  # noqa: E402
from rag.config import load_config  # noqa: E402
from rag.pipeline import RAGPipeline, Resources  # noqa: E402


def main():
    """Punctul de intrare: colectează scorurile, caută pragurile optime și le salvează."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-false-abstention", type=float, default=0.10)
    args = ap.parse_args()

    cfg = load_config()
    qs = ev.load_questions(cfg["paths"]["questions"], args.split)
    pipe = RAGPipeline(Resources(cfg), "proposed_no_gates")

    # ---- Pasul 1: colectarea scorurilor și a deciziei LLM-ului pentru fiecare întrebare ----
    obs = []
    for q in qs:
        out = pipe.ask(q["question"])
        obs.append({
            "id": q["id"],
            "answerable": q["answerable"],
            "sim": out["top_scores"]["vector"],
            "bm25": out["top_scores"]["bm25"],
            "rerank": out["top_scores"]["rerank"] or 0.0,
            "llm_refused": out["abstained"],
        })
        o = obs[-1]
        print(f"{q['id']} {'A' if q['answerable'] else 'U'} sim={o['sim']:.3f} bm25={o['bm25']:.2f} "
              f"rerank={o['rerank']:.3f} llm_refused={o['llm_refused']}")

    n_ans = sum(o["answerable"] for o in obs)
    n_una = len(obs) - n_ans

    # ---- Pasul 2: grila de praguri candidate ----
    grid_sim = np.round(np.arange(0.70, 0.93, 0.01), 2)
    grid_bm25 = [0.0, 2, 4, 6, 8, 10, 12, 15, 20, float("inf")]
    grid_rr = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]

    # Porțile 1-2 pot doar ADĂUGA abțineri. Dacă LLM-ul singur greșește deja mai mult decât
    # limita, limita devine nivelul LLM-ului (porțile nu au voie să adauge abțineri greșite).
    llm_only_far = sum(o["llm_refused"] and o["answerable"] for o in obs) / max(n_ans, 1)
    max_far = max(args.max_false_abstention, llm_only_far)
    print(f"Abțineri greșite doar din LLM: {llm_only_far:.2f} -> limită folosită: {max_far:.2f}")

    # ---- Pasul 3: căutarea exhaustivă a celei mai bune combinații ----
    best, best_key = None, None
    for ts, tb, tr in itertools.product(grid_sim, grid_bm25, grid_rr):
        # 3a. simularea deciziilor pentru această combinație
        tp = fp = gate_tp = 0
        for o in obs:
            gated = (o["sim"] < ts and o["bm25"] < tb) or o["rerank"] < tr
            abstain = gated or o["llm_refused"]
            gate_tp += gated and not o["answerable"]   # întrebări fără răspuns oprite de porți
            if abstain and not o["answerable"]:
                tp += 1
            elif abstain and o["answerable"]:
                fp += 1

        # 3b. eliminarea combinațiilor cu prea multe abțineri greșite
        far = fp / n_ans if n_ans else 0
        if far > max_far + 1e-9:
            continue

        # 3c. F1-ul abținerii
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / n_una if n_una else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0

        # 3d. criteriul de alegere, în ordinea priorităților: F1 maxim, apoi cât mai puține
        #     abțineri greșite, apoi porți care opresc singure cât mai multe întrebări fără
        #     răspuns (fără să depindă de LLM), apoi praguri cât mai permisive
        key = (round(f1, 6), -fp, gate_tp, -ts, -tr, -(tb if tb != float("inf") else 1e9))
        if best_key is None or key > best_key:
            best_key = key
            best = {"tau_sim": float(ts), "tau_bm25": float(tb if tb != float("inf") else 1e9),
                    "tau_rerank": float(tr), "dev_f1": f1, "dev_false_abstention": far,
                    "dev_unanswerable_recall": rec, "dev_caught_by_gates": gate_tp}

    llm_only_rec = sum(o["llm_refused"] and not o["answerable"] for o in obs) / max(n_una, 1)
    print(f"\nDoar LLM (stratul 3): recall abținere = {llm_only_rec:.2f}")
    print("Praguri alese:", json.dumps(best, indent=2))

    # ---- Pasul 4: salvarea pragurilor și a observațiilor (pentru raport) ----
    path = Path(cfg["paths"]["thresholds"])
    path.write_text(json.dumps({k: best[k] for k in ("tau_sim", "tau_bm25", "tau_rerank")}, indent=2),
                    encoding="utf-8")
    (Path(cfg["paths"]["index_dir"]) / "calibration_observations.json").write_text(
        json.dumps({"observations": obs, "chosen": best}, indent=2), encoding="utf-8")
    print(f"Salvat în {path}")


if __name__ == "__main__":
    main()
