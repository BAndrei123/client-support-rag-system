"""Logica de abținere: când asistentul trebuie să spună „Nu dispun de suficiente informații”.

Rol:
    Implementează cerința din tema P05: pentru întrebările al căror răspuns nu există în baza
    de cunoștințe, sistemul trebuie să indice că nu are suficiente informații, în loc să
    genereze un răspuns nesusținut.

    Abținerea este împărțită în straturi, de la cel mai ieftin la cel mai scump:
      1. Poarta de retrieval  – înainte de LLM: nici căutarea semantică, nici cea lexicală
                                nu găsesc ceva suficient de apropiat de întrebare.
      2. Poarta de reranking  – „Context selection”: rămân doar fragmentele cu scor
                                cross-encoder >= tau_rerank; dacă nu rămâne niciunul -> abținere.
      3. Generare ancorată    – LLM-ul poate răspunde answerable=false (generator.py);
                                3b. un răspuns care spune de fapt „nu am informații” este tratat
                                    tot ca abținere (activ în toate profilurile).
      4. Verificare citări    – un răspuns fără citări valide nu este susținut -> abținere;
                                4b. orice număr din răspuns trebuie să apară în fragmentele selectate;
                                4c. un răspuns „Nu, …” trebuie susținut de o negație explicită copiată
                                    din fragmente (câmpul "evidence").

    Straturile 1-2 sunt definite aici; straturile 3-4 sunt în `generator.py`
    și sunt aplicate în `pipeline.py`.
"""
from dataclasses import dataclass

# Codurile motivelor de abținere (apar în rezultate, în interfață și în analiza erorilor)
LOW_RETRIEVAL = "low_retrieval"
LOW_RERANK = "low_rerank"
LLM_UNANSWERABLE = "llm_unanswerable"
INVALID_CITATIONS = "invalid_citations"
UNGROUNDED_NUMBERS = "ungrounded_numbers"
HIDDEN_REFUSAL = "llm_hidden_refusal"
UNSUPPORTED_NEGATION = "unsupported_negation"

# Explicațiile afișate utilizatorului pentru fiecare motiv
REASON_LABELS_RO = {
    LOW_RETRIEVAL: "Nu s-au găsit documente suficient de apropiate de întrebare.",
    LOW_RERANK: "Fragmentele găsite nu sunt suficient de relevante pentru întrebare.",
    LLM_UNANSWERABLE: "Modelul a constatat că fragmentele nu conțin răspunsul.",
    INVALID_CITATIONS: "Răspunsul generat nu putea fi susținut cu surse valide.",
    UNGROUNDED_NUMBERS: "Răspunsul conținea valori numerice care nu apar în documente.",
    HIDDEN_REFUSAL: "Modelul a formulat un răspuns, dar acesta spune că informația lipsește din documente.",
    UNSUPPORTED_NEGATION: "Răspunsul negativ („Nu, …”) nu este susținut de o negație explicită din documente.",
}


@dataclass
class Thresholds:
    """Pragurile folosite de porțile de abținere.

    Atribute:
        tau_sim:    similaritatea cosinus minimă a celui mai apropiat fragment (căutare semantică).
        tau_bm25:   scorul BM25 minim al celui mai bun fragment (căutare lexicală).
        tau_rerank: scorul minim de relevanță (cross-encoder) pentru ca un fragment să ajungă la LLM.
    """

    tau_sim: float
    tau_bm25: float
    tau_rerank: float

    @classmethod
    def from_config(cls, cfg: dict) -> "Thresholds":
        """Construiește pragurile din configurație (eventual suprascrise de cele calibrate).

        Argumente:
            cfg: configurația returnată de `load_config`.

        Returnează:
            Obiectul `Thresholds`.
        """
        t = cfg["thresholds"]
        return cls(float(t["tau_sim"]), float(t["tau_bm25"]), float(t["tau_rerank"]))


def retrieval_gate(top_scores: dict, th: Thresholds) -> bool:
    """Stratul 1: decide dacă întrebarea are măcar o potrivire plauzibilă în documente.

    Regulă: întrebarea trece dacă CEL PUȚIN UN semnal este suficient de puternic
    (semantic SAU lexical). Asistentul se abține doar când ambele sunt slabe, pentru că:
        - o reformulare cu alte cuvinte are scor BM25 mic, dar similaritate semantică mare;
        - un cod de produs sau un nume exact are scor BM25 mare, chiar dacă vectorul e ambiguu.

    Argumente:
        top_scores: scorurile maxime per index, de la `Retriever.search`
                    (ex. {"vector": 0.87, "bm25": 12.3}).
        th:         pragurile.

    Returnează:
        True = trece mai departe; False = abținere cu motivul `low_retrieval`.
    """
    # ---- Pasul 1: evaluarea fiecărui semnal disponibil ----
    signals = []
    if "vector" in top_scores:
        signals.append(top_scores["vector"] >= th.tau_sim)
    if "bm25" in top_scores:
        signals.append(top_scores["bm25"] >= th.tau_bm25)

    # ---- Pasul 2: trece dacă măcar un semnal e suficient (fără semnale -> trece) ----
    return any(signals) if signals else True


def select_context(hits: list[dict], th: Thresholds, k_context: int) -> list[dict]:
    """Stratul 2 („Context selection”): alege fragmentele care ajung la LLM.

    Pragul `tau_rerank` decide doar DACĂ există ceva relevant: dacă niciun fragment nu îl
    atinge, lista este goală și pipeline-ul se abține (motivul `low_rerank`). Altfel se păstrează
    primele `k_context` fragmente în ordinea primită (RRF combinat cu reranker-ul), fără filtrare
    individuală: un fragment corect poate primi un scor mic de la cross-encoderul mic, dar un loc
    bun în căutare (ex. „Metode de livrare și costuri”, scor 0.002). Așa este simulat pragul și
    în `scripts/calibrate.py` (care folosește doar scorul maxim). Fragmentele fără scor de
    reranking (profil fără reranker) trec.

    Argumente:
        hits:      rezultatele reordonate de reranker.
        th:        pragurile.
        k_context: numărul maxim de fragmente trimise LLM-ului.

    Returnează:
        Lista fragmentelor selectate (poate fi goală).
    """
    if hits and max(h["scores"].get("rerank", 1.0) for h in hits) < th.tau_rerank:
        return []
    return hits[:k_context]
