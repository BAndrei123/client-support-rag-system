"""Metricile experimentului (cerute de tema P05: „Evaluare minimă”).

Rol:
    Măsoară calitatea asistentului pe setul de întrebări etichetate:
        - Retrieval:   Recall@K și Hit@K (documentele corecte apar în primele K rezultate?);
        - Răspuns:     corectitudine prin cuvinte-cheie (deterministă) și prin LLM-as-judge;
        - Fidelitate:  faithfulness (răspunsul e susținut de fragmentele citate?);
        - Abținere:    rata răspunsurilor nesusținute, rata abținerilor greșite, precision/recall/F1;
        - Performanță: timpul mediu și percentila 95 a timpului de răspuns.

Termeni:
    întrebare „answerable”   – răspunsul există în baza de cunoștințe;
    întrebare „unanswerable” – răspunsul NU există; corect este ca asistentul să se abțină.
"""
import json
import re
from pathlib import Path

import numpy as np

from .indexes import normalize_ro


def load_questions(path: str, split: str | None = None) -> list[dict]:
    """Încarcă întrebările etichetate din fișierul JSONL.

    Argumente:
        path:  calea către `questions.jsonl` (o întrebare JSON pe fiecare linie).
        split: "dev", "test" sau None/"all" pentru toate întrebările.

    Returnează:
        Lista întrebărilor din split-ul cerut.
    """
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if split in (None, "all") or r["split"] == split]


# =====================================================================================
#  Metrici de retrieval
# =====================================================================================
def ranked_docs(ranked_chunk_ids: list[str]) -> list[str]:
    """Transformă clasamentul de fragmente într-un clasament de documente (fără duplicate).

    Exemplu: ["retur#1", "retur#3", "livrare#2"] -> ["retur", "livrare"].
    Evaluarea se face la nivel de document, pentru că etichetele (`gold_doc_ids`) sunt documente.
    """
    return list(dict.fromkeys(cid.split("#")[0] for cid in ranked_chunk_ids))


def recall_at_k(ranked_chunk_ids, gold_doc_ids, k) -> float:
    """Recall@K: ce proporție din documentele corecte apare în primele K documente găsite.

    Exemplu: 2 documente corecte, dintre care 1 în top-3 -> Recall@3 = 0.5.
    """
    top = set(ranked_docs(ranked_chunk_ids)[:k])
    return len(top & set(gold_doc_ids)) / len(gold_doc_ids)


def hit_at_k(ranked_chunk_ids, gold_doc_ids, k) -> float:
    """Hit@K: 1 dacă cel puțin un document corect apare în primele K, altfel 0."""
    return float(bool(set(ranked_docs(ranked_chunk_ids)[:k]) & set(gold_doc_ids)))


# =====================================================================================
#  Corectitudinea răspunsului (deterministă, pe bază de cuvinte-cheie)
# =====================================================================================
def _norm_answer(text: str) -> str:
    """Normalizează un răspuns: fără diacritice, litere mici, fără separatori în numere (6.499 -> 6499)."""
    text = normalize_ro(text)
    return re.sub(r"(?<=\d)[.,](?=\d)", "", text)


def _alt_matches(alt: str, text: str) -> bool:
    """Verifică dacă o alternativă de cuvânt-cheie apare în textul normalizat.

    Reguli:
        - cuvintele scurte (<= 3 litere) și numerele se potrivesc doar ca cuvânt întreg
          („nu” nu trebuie să se potrivească în „numărul”, „3” nu trebuie să se potrivească în „30”);
        - cuvintele mai lungi pot avea un sufix („client” se potrivește în „clientul”).
    """
    alt = _norm_answer(alt)
    full_word = len(alt) <= 3 or alt[-1].isdigit()
    pattern = r"(?<!\w)" + re.escape(alt) + (r"(?!\w)" if full_word else "")
    return re.search(pattern, text) is not None


def keyword_correct(answer: str, keywords: list[str]) -> bool:
    """Verifică dacă răspunsul conține toate informațiile-cheie așteptate.

    Fiecare element din `keywords` trebuie să apară în răspuns; un element de forma „a|b”
    este satisfăcut de oricare dintre alternative.
    Exemplu: keywords = ["67", "179"] -> răspunsul trebuie să conțină atât 67, cât și 179.

    Argumente:
        answer:   răspunsul asistentului.
        keywords: cuvintele-cheie din setul de evaluare.

    Returnează:
        True dacă toate cuvintele-cheie sunt prezente.
    """
    text = _norm_answer(answer)
    return all(any(_alt_matches(a, text) for a in kw.split("|")) for kw in keywords)


# =====================================================================================
#  LLM-as-judge (evaluare cu un model de limbaj)
# =====================================================================================
FAITH_PROMPT = """Ești un evaluator strict. Verifică dacă RĂSPUNSUL este complet susținut de FRAGMENTE.
Un răspuns este susținut doar dacă fiecare afirmație factuală din el (cifre, prețuri, termene, condiții)
apare în fragmente sau rezultă direct din ele.

FRAGMENTE:
{context}

ÎNTREBARE: {question}
RĂSPUNS: {answer}

Răspunde strict JSON: {{"supported": true/false, "explanation": "<scurt>"}}"""

CORRECT_PROMPT = """Ești un evaluator. Compară RĂSPUNSUL asistentului cu RĂSPUNSUL DE REFERINȚĂ.
Răspunsul este corect dacă transmite aceeași informație esențială (poate fi formulat diferit,
poate conține detalii suplimentare corecte), fără să o contrazică.

ÎNTREBARE: {question}
RĂSPUNS DE REFERINȚĂ: {gold}
RĂSPUNSUL ASISTENTULUI: {answer}

Răspunde strict JSON: {{"correct": true/false}}"""


def judge_faithfulness(judge_llm, question, answer, context_chunks) -> bool:
    """Faithfulness: întreabă un LLM evaluator dacă răspunsul este susținut de fragmentele citate.

    Argumente:
        judge_llm:      instanța `LocalLLM` folosită ca evaluator.
        question:       întrebarea.
        answer:         răspunsul asistentului.
        context_chunks: fragmentele citate (sau toate fragmentele din context).

    Returnează:
        True dacă evaluatorul consideră răspunsul susținut.
    """
    ctx = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in context_chunks)
    out = judge_llm.ask_json(FAITH_PROMPT.format(context=ctx, question=question, answer=answer))
    return bool(out.get("supported", False))


def judge_correctness(judge_llm, question, gold, answer) -> bool:
    """Corectitudine prin LLM-as-judge: compară răspunsul cu răspunsul de referință.

    Completează verificarea cu cuvinte-cheie, care poate fi prea strictă la reformulări.

    Returnează:
        True dacă evaluatorul consideră răspunsul corect.
    """
    out = judge_llm.ask_json(CORRECT_PROMPT.format(question=question, gold=gold, answer=answer))
    return bool(out.get("correct", False))


# =====================================================================================
#  Agregarea rezultatelor
# =====================================================================================
def summarize(rows: list[dict]) -> dict:
    """Agregă rezultatele individuale ale unui profil în metricile finale.

    Pentru abținere, clasa „pozitivă” este întrebarea fără răspuns:
        TP = întrebare fără răspuns la care asistentul s-a abținut (corect);
        FP = întrebare cu răspuns la care asistentul s-a abținut (abținere greșită);
        FN = întrebare fără răspuns la care asistentul a răspuns (răspuns nesusținut).

    Argumente:
        rows: câte un dicționar pentru fiecare întrebare (construit în `scripts/run_eval.py`).

    Returnează:
        Dicționarul metricilor (valorile sunt între 0 și 1, cu excepția numerelor și timpilor).
    """
    # ---- Pasul 1: împărțirea întrebărilor ----
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not r["abstained"]]

    def mean(xs):
        """Media valorilor, ignorând valorile lipsă (None); NaN dacă nu există valori."""
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else float("nan")

    # ---- Pasul 2: matricea de confuzie a abținerii ----
    tp = sum(1 for r in una if r["abstained"])
    fp = sum(1 for r in ans if r["abstained"])
    fn = len(una) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    lat = [r["latency_s"] for r in rows]

    # ---- Pasul 3: metricile finale ----
    return {
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(una),
        # Retrieval (doar întrebările cu răspuns au documente corecte)
        "recall@1": mean([r["recall@1"] for r in ans]),
        "recall@3": mean([r["recall@3"] for r in ans]),
        "recall@5": mean([r["recall@5"] for r in ans]),
        "hit@3": mean([r["hit@3"] for r in ans]),
        # Corectitudinea răspunsurilor
        "answer_correctness_kw": mean([r["correct_kw"] for r in ans]),
        "answer_correctness_judge": mean([r.get("correct_judge") for r in ans]),
        "overall_accuracy": mean([r["correct_overall"] for r in rows]),
        # Fidelitate față de surse
        "faithfulness": mean([r.get("faithful") for r in answered]),
        # Abținere
        "unsupported_answer_rate": fn / len(una) if una else float("nan"),
        "hallucination_rate_answered": mean(
            [None if r.get("faithful") is None else 1.0 - r["faithful"] for r in answered]
        ),
        "false_abstention_rate": fp / len(ans) if ans else float("nan"),
        "abstention_precision": prec,
        "abstention_recall": rec,
        "abstention_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        # Timp de răspuns
        "latency_mean_s": mean(lat),
        "latency_p95_s": float(np.percentile(lat, 95)) if lat else float("nan"),
    }
