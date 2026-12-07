"""Experimentul principal: compară configurațiile asistentului pe aceleași întrebări etichetate.

Rol:
    Rulează fiecare profil din config.yaml (baseline, proposed și ablațiile) pe același set de
    întrebări, calculează metricile cerute de tema P05 și salvează rezultatele în `results/`:
        runs_<profil>_<split>.csv – rezultatul fiecărei întrebări (pentru analiza erorilor);
        summary_<split>.csv/.json/.md – metricile agregate, câte o coloană per profil;
        comparison_<split>.png – grafic comparativ pentru prezentare.

Utilizare:
    python scripts/run_eval.py --split test --profiles baseline proposed
    python scripts/run_eval.py --split test --profiles baseline proposed --no-judge   # fără LLM-judge
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

# Permite importul pachetului `rag` din folderul src/ și afișarea diacriticelor în consola Windows
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rag import evaluation as ev  # noqa: E402
from rag.config import load_config  # noqa: E402
from rag.llm import LocalLLM  # noqa: E402
from rag.pipeline import RAGPipeline, Resources  # noqa: E402


def evaluate_profile(pipe, questions, judge, use_judge=True):
    """Rulează un profil pe toate întrebările și calculează metricile fiecărei întrebări.

    Pentru fiecare întrebare:
        1. Obține răspunsul pipeline-ului și măsoară timpul.
        2. Salvează informațiile de bază (răspuns, abținere, motiv, scoruri).
        3. Dacă întrebarea are răspuns: Recall@K, Hit@3, corectitudine (cuvinte-cheie și judge).
           Dacă nu are răspuns: corect = asistentul s-a abținut.
        4. Dacă asistentul a răspuns: faithfulness față de fragmentele citate (LLM-judge).
        5. Afișează progresul.

    Argumente:
        pipe:      instanța `RAGPipeline` a profilului.
        questions: întrebările etichetate.
        judge:     `LocalLLM` folosit ca evaluator.
        use_judge: False = fără LLM-judge (mai rapid; câmpurile respective rămân goale).

    Returnează:
        Lista rezultatelor, câte un dicționar pentru fiecare întrebare.
    """
    rows = []
    for i, q in enumerate(questions, 1):
        # ---- Pasul 1: răspunsul și timpul de răspuns ----
        t0 = time.perf_counter()
        out = pipe.ask(q["question"])
        latency = time.perf_counter() - t0

        # ---- Pasul 2: informațiile de bază ----
        row = {
            "id": q["id"],
            "type": q["type"],
            "answerable": q["answerable"],
            "question": q["question"],
            "answer": out["answer"],
            "abstained": out["abstained"],
            "reason": out["reason"],
            "citations": ";".join(out["citations"]),
            "top_vector": out["top_scores"].get("vector"),
            "top_bm25": out["top_scores"].get("bm25"),
            "top_rerank": out["top_scores"].get("rerank"),
            "latency_s": latency,
        }

        # ---- Pasul 3: metrici de retrieval și corectitudine ----
        if q["answerable"]:
            for k in (1, 3, 5):
                row[f"recall@{k}"] = ev.recall_at_k(out["ranked_ids"], q["gold_doc_ids"], k)
            row["hit@3"] = ev.hit_at_k(out["ranked_ids"], q["gold_doc_ids"], 3)
            # O abținere la o întrebare cu răspuns este întotdeauna incorectă
            row["correct_kw"] = (not out["abstained"]) and ev.keyword_correct(out["answer"], q["keywords"])
            if use_judge and not out["abstained"]:
                row["correct_judge"] = ev.judge_correctness(judge, q["question"], q["gold_answer"], out["answer"])
            elif use_judge:
                row["correct_judge"] = False
            row["correct_overall"] = row["correct_kw"]
        else:
            # Întrebare fără răspuns în documente: corect este doar „nu știu”
            row["correct_overall"] = out["abstained"]

        # ---- Pasul 4: faithfulness (doar pentru răspunsurile date) ----
        if use_judge and not out["abstained"]:
            cited = [c for c in out["context"] if c["id"] in out["citations"]] or out["context"]
            row["faithful"] = ev.judge_faithfulness(judge, q["question"], out["answer"], cited)

        # ---- Pasul 5: progresul ----
        status = "ABȚINERE" if out["abstained"] else "răspuns"
        print(f"  [{i:>2}/{len(questions)}] {q['id']} ({'A' if q['answerable'] else 'U'}) -> {status:8s} "
              f"{latency:5.1f}s  {out['answer'][:70]!r}")
        rows.append(row)
    return rows


def main():
    """Punctul de intrare: rulează profilurile cerute și salvează rezultatele și graficul."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--profiles", nargs="+", default=["baseline", "proposed"])
    ap.add_argument("--no-judge", action="store_true", help="fără LLM-as-judge (mai rapid)")
    args = ap.parse_args()

    # ---- Pasul 1: configurația, întrebările și folderul de rezultate ----
    cfg = load_config()
    out_dir = Path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = ev.load_questions(cfg["paths"]["questions"], args.split)
    print(f"{len(questions)} întrebări ({args.split}); praguri: {cfg['thresholds']}")

    # ---- Pasul 2: resursele comune (reranker-ul doar dacă vreun profil îl folosește) ----
    needs_rr = any(cfg["profiles"][p]["rerank"] for p in args.profiles)
    res = Resources(cfg, load_reranker=needs_rr)
    judge = LocalLLM(cfg["models"]["judge_llm"], cfg["models"]["ollama_host"])

    # ---- Pasul 3: evaluarea fiecărui profil ----
    summaries = {}
    for prof in args.profiles:
        print(f"\n=== Profil: {prof} ===")
        pipe = RAGPipeline(res, prof)
        pipe.ask("test încălzire")  # încălzire: încarcă modelul în Ollama, ca prima latență să nu fie distorsionată
        rows = evaluate_profile(pipe, questions, judge, use_judge=not args.no_judge)
        pd.DataFrame(rows).to_csv(out_dir / f"runs_{prof}_{args.split}.csv", index=False, encoding="utf-8-sig")
        summaries[prof] = ev.summarize(rows)

    # ---- Pasul 4: salvarea tabelului comparativ (CSV, JSON, Markdown) ----
    df = pd.DataFrame(summaries)
    df.to_csv(out_dir / f"summary_{args.split}.csv", encoding="utf-8-sig")
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    md = [
        f"# Rezultate experiment ({args.split}, {len(questions)} întrebări)",
        "",
        f"LLM: `{cfg['models']['llm']}` · Judge: `{cfg['models']['judge_llm']}` · "
        f"Embeddings: `{cfg['models']['embedding']}` · Reranker: `{cfg['models']['reranker']}`",
        f"Praguri: {cfg['thresholds']}",
        "",
        df.round(3).to_markdown(),
    ]
    (out_dir / f"summary_{args.split}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + df.round(3).to_string())

    # ---- Pasul 5: graficul comparativ (opțional) ----
    try:
        plot(summaries, out_dir, args.split)
    except Exception as e:
        print("Grafic nereușit:", e)


def plot(summaries, out_dir, split):
    """Desenează graficul cu bare care compară profilurile pe metricile principale.

    Argumente:
        summaries: {profil: metrici} de la `evaluation.summarize`.
        out_dir:   folderul în care se salvează imaginea.
        split:     numele split-ului (apare în titlu și în numele fișierului).
    """
    import matplotlib.pyplot as plt

    # Metricile afișate; „(↓)” marchează metricile la care o valoare mai mică e mai bună
    metrics = ["recall@3", "answer_correctness_kw", "faithfulness",
               "unsupported_answer_rate", "false_abstention_rate", "abstention_f1"]
    labels = ["Recall@3", "Corectitudine", "Faithfulness",
              "Răsp. nesusținute\n(↓)", "Abțineri greșite\n(↓)", "F1 abținere"]
    profs = list(summaries)
    x = range(len(metrics))
    w = 0.8 / len(profs)  # lățimea unei bare, ca toate profilurile să încapă într-un grup

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for j, p in enumerate(profs):
        vals = [summaries[p][m] for m in metrics]
        bars = ax.bar([i + j * w for i in x], vals, w, label=p)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks([i + w * (len(profs) - 1) / 2 for i in x], labels)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.set_title(f"Baseline vs. Proposed ({split})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / f"comparison_{split}.png", dpi=150)


if __name__ == "__main__":
    main()
