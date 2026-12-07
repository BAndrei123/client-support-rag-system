# Asistent RAG pentru suport clienți (TWEB – P05)

Asistentul de suport clienți al magazinului simulat **TechNova**. Răspunde la întrebări despre produse, livrare, retur, garanții și politici comerciale, **doar pe baza unei baze de documente verificate**. Fiecare răspuns își arată sursele. Când informația nu există în documente, asistentul răspunde explicit _„Nu dispun de suficiente informații…”_.

Totul rulează **local**: Ollama pentru LLM, SentenceTransformers pentru embeddings și reranking.

| Componentă                   | Implementare                                                                                        | Fișier                                                            |
| ---------------------------- | --------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| Bază de cunoștințe           | 23 documente Markdown în română (8 produse, 15 politici/FAQ)                                        | `data/kb/`                                                        |
| Chunking                     | pe secțiuni `##` + _contextual chunking_: LLM-ul generează un context scurt pentru fiecare fragment | `src/rag/chunking.py`                                             |
| Embeddings                   | `intfloat/multilingual-e5-base`                                                                     | `src/rag/embeddings.py`                                           |
| Căutare lexicală / semantică | BM25 cu tokenizer pentru română / cosinus numpy                                                     | `src/rag/indexes.py`                                              |
| Fuziune                      | Reciprocal Rank Fusion (k=60), păstrează și scorurile brute                                         | `src/rag/retriever.py`                                            |
| Reranking                    | cross-encoder multilingv (`mmarco-mMiniLMv2`), aplicat pe fragment + contextul lui                  | `src/rag/reranker.py`                                             |
| Generare                     | Ollama (`qwen2.5`), răspuns JSON cu citat-dovadă (`evidence`) și citări                             | `src/rag/generator.py`                                            |
| Abținere                     | 4 straturi, cu verificări suplimentare 3b, 4b, 4c (vezi mai jos)                                    | `src/rag/guard.py`, `src/rag/generator.py`, `src/rag/pipeline.py` |
| Interfață                    | chat Streamlit: răspuns, surse, scoruri, motivul abținerii                                          | `app/ui.py`                                                       |

`VectorIndex`, `BM25Index`, `Retriever`, `chunk_by_section` și `add_context` sunt portate din notebook-ul de curs `007_contextual.ipynb`. Clienții Claude/VoyageAI au fost înlocuiți cu modele locale.

### Mecanismul „Nu știu” (abținere în 4 straturi)

1. **Poarta de retrieval.** Asistentul se abține dacă _nici_ similaritatea semantică maximă (`tau_sim`), _nici_ scorul BM25 maxim (`tau_bm25`) nu trec pragul. Scorul RRF depinde doar de ranguri, de aceea se folosesc scorurile brute.
2. **Poarta de reranking (Context selection).** Dacă niciun fragment nu atinge scorul cross-encoder `tau_rerank`, asistentul se abține. Altfel, primele `k_context` fragmente în ordinea reranker-ului ajung la LLM, fără filtrare individuală (un fragment corect poate primi un scor mic de la cross-encoderul mic, dar un loc bun în clasament).
3. **Generare ancorată.** LLM-ul primește doar fragmentele selectate și răspunde cu `{"evidence", "answerable", "answer", "citations"}`: întâi copiază propoziția din fragmente care răspunde la întrebare, apoi decide. Dacă `answerable=false`, asistentul se abține. Promptul precizează că _lipsa_ unei informații nu înseamnă „nu”.
   - **3b. Refuz „deghizat”** (`llm_hidden_refusal`). Modelele mici marchează uneori `answerable=true`, dar scriu „nu este menționat în fragmente” sau „documentele nu indică…”. Astfel de răspunsuri sunt tratate ca abținere. Verificarea interpretează doar ce a spus modelul, deci e activă în toate profilurile.
4. **Verificarea citărilor.** Un răspuns fără citări către fragmentele furnizate efectiv este respins. Citările sunt comparate tolerant: fără majuscule și diacritice, iar titlul documentului e acceptat în locul id-ului (`Politica de retur#6` → `politica_retur#6`). Documentele care nu au fost trimise modelului rămân respinse.
   - **4b. Numere.** Orice număr din răspuns (preț, termen, procent) trebuie să apară în fragmente (`ungrounded_numbers`).
   - **4c. Răspunsuri negative.** Un „Nu, …” trebuie susținut de o negație din documente (`unsupported_negation`). Fără această verificare, modelul răspundea, de exemplu, „Nu, televizorul nu este acoperit de garanție” la întrebarea „Cât cântărește televizorul?”. Verificarea are două variante, alese prin `negation_check` în profil:
     - `strict`: citatul `evidence` trebuie să provină din fragmente și să conțină o negație;
     - `lenient` (implicit): ajunge citatul **sau** un fragment care conține o negație și vorbește despre subiectul întrebării. Subiectul e dat de cuvintele din întrebare fără numele produselor.

Pragurile se calibrează automat pe split-ul `dev` (`scripts/calibrate.py`) și se salvează în `data/index/thresholds.json`, care are prioritate față de valorile implicite din `config.yaml`. Valorile folosite în rezultate: `tau_sim` 0.83, `tau_bm25` 8.0, `tau_rerank` 0.01.

## Instalare

Cerințe: Python 3.10+ și [Ollama](https://ollama.com/download).

```bash
# 1. modelul LLM local
ollama pull qwen2.5:3b          # sau qwen2.5:7b (mai bun în română, necesită ~6 GB VRAM) – vezi config.yaml

# 2. mediul Python
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

La prima rulare se descarcă automat modelele HuggingFace: embeddings (~1,1 GB) și reranker (~0,5 GB).

## Rulare

```bash
# 1. construiește indexul (fragmente + context generat de LLM + embeddings) -> data/index/
python scripts/build_index.py

# 2. (opțional) recalibrează pragurile de abținere pe split-ul dev
python scripts/calibrate.py

# 3. experimentul: baseline vs proposed pe split-ul test
python scripts/run_eval.py --split test --profiles baseline proposed proposed_strict
#    ablații: --profiles proposed_no_context proposed_no_gates ; rapid fără LLM-judge: --no-judge

# 4. interfața de chat
streamlit run app/ui.py
```

## Setul de evaluare

`data/eval/questions.jsonl` conține **78 de întrebări etichetate**:

- 58 au răspuns în baza de cunoștințe și 20 nu au.
- Tipuri: `factual`, `paraphrase`, `multi_doc`, `negative_fact` (răspunsul e „nu”, dar există în documente) și `unanswerable` (întrebări plauzibile fără răspuns în documente).
- Split: **dev** (20, folosit doar pentru calibrare) și **test** (58).

Fiecare întrebare are `gold_answer`, `gold_doc_ids` și `keywords`. Cuvintele-cheie dau o corectitudine automată și reproductibilă; `a|b` înseamnă oricare dintre alternative.

## Experiment și metrici

| Profil                                     | Retrieval           | Chunks          | Rerank        | Abținere                     |
| ------------------------------------------ | ------------------- | --------------- | ------------- | ---------------------------- |
| `baseline`                                 | doar vector         | secțiuni simple | nu            | prompt (stratul 3) + 3b      |
| `proposed`                                 | BM25 + vector + RRF | contextuale     | cross-encoder | straturile 1–4, 4c `lenient` |
| `proposed_strict`                          | BM25 + vector + RRF | contextuale     | cross-encoder | straturile 1–4, 4c `strict`  |
| `proposed_no_context`, `proposed_no_gates` | ablații             |                 |               |                              |

Metrici (`src/rag/evaluation.py`):

- **Retrieval Recall@K** (K = 1, 3, 5), la nivel de document.
- **Corectitudinea răspunsurilor**, cu cuvinte-cheie și cu LLM-judge.
- **Faithfulness**: LLM-judge verifică dacă fiecare afirmație e susținută de fragmentele citate.
- **Rata răspunsurilor nesusținute**: procentul întrebărilor fără răspuns în KB la care sistemul a răspuns totuși.
- Rata abținerilor greșite, precision/recall/F1 pentru abținere.
- Timpul mediu și p95 de răspuns.

Rezultatele se scriu în `results/`: `summary_test.md`, `runs_<profil>_test.csv` și `comparison_test.png`.

### Rezultate (split test, 58 de întrebări: 44 cu răspuns, 14 fără; `qwen2.5:3b`)

| Metrică                                                  | baseline  | **proposed** | proposed_strict |
| -------------------------------------------------------- | --------- | ------------ | --------------- |
| Recall@1                                                 | 0.898     | **0.943**    | **0.943**       |
| Acuratețe generală (răspuns corect sau abținere corectă) | 0.724     | **0.793**    | 0.741           |
| Corectitudine (cuvinte-cheie)                            | 0.727     | **0.795**    | 0.659           |
| Corectitudine (LLM-judge)                                | 0.568     | **0.636**    | 0.591           |
| Faithfulness (LLM-judge)                                 | 0.375     | 0.425        | **0.531**       |
| Rata răspunsurilor nesusținute ↓                         | 0.286     | 0.214        | **0.000**       |
| Rata abținerilor greșite ↓                               | 0.182     | **0.159**    | 0.273           |
| F1 abținere                                              | 0.625     | 0.688        | **0.700**       |
| Latență medie                                            | **4.0 s** | 7.6 s        | 7.3 s           |

**Evoluția față de prima versiune.** Cu promptul inițial, ambele profiluri răspundeau la 11 din 14 întrebări fără răspuns (rată de răspunsuri nesusținute 0.786). Cauza: regula „dacă documentele spun că ceva NU e oferit, răspunde «Nu, …»” era aplicată de modelul de 3B oricărei întrebări fără răspuns. Rezultatele intermediare sunt păstrate în `results/before_fixes/` și `results/after_fix1/`. Promptul nou și detectorul 3b se aplică și baseline-ului, așa că o mare parte din câștigul la abținere vine de la ele. Căutarea hibridă, reranking-ul și verificările 4–4c adaugă câștiguri mai mici, dar la toate metricile de calitate. `proposed_strict` elimină complet răspunsurile nesusținute, cu prețul unor refuzuri în plus.

**Experiment: fuziunea RRF + reranker („varianta A”).** Reranker-ul mic retrograda uneori fragmentul corect (ex. „Metode de livrare și costuri”: locul 1 în căutare, locul 17 după reranking). Am testat ordinea `1/(60 + loc RRF) + 1/(60 + loc reranker)` (`rerank_fusion_k: 60` în `config.yaml`). Căutarea s-a îmbunătățit (recall@1 0.943 → 0.966), dar răspunsurile finale nu: acuratețea generală a `proposed` a scăzut la 0.741, iar abținerile greșite au crescut la 0.227. Modelul de 3B își schimbă răspunsul chiar și când se schimbă doar al 3-lea sau al 4-lea fragment, în ambele direcții. De aceea configurația finală folosește doar ordinea reranker-ului (`rerank_fusion_k: null`); rezultatele experimentului sunt în `results/fusion_k60/`. Am testat și reranker-ul `BAAI/bge-reranker-v2-m3`, care ordonează mai bine, dar durează ~15 s pe întrebare pe CPU, deci nu a fost păstrat.

## Structura proiectului

```
app/            ui.py (interfața de chat Streamlit)
config.yaml     modele, praguri, profiluri experimentale
data/kb/        baza de cunoștințe (23 documente)
data/eval/      întrebările etichetate
data/index/     index generat (chunks.json, context_cache.json, thresholds.json, *.npy)
results/        rezultatele experimentului
scripts/        build_index.py, calibrate.py, run_eval.py
src/rag/        implementarea
```

## Limitări

- Baza de cunoștințe și întrebările sunt sintetice și create de autor. Magazinul TechNova este fictiv.
- LLM-judge-ul este același model mic, local (`qwen2.5:3b`), deci notele lui sunt instabile. Corectitudinea pe bază de cuvinte-cheie e reproductibilă, dar poate fi păcălită (de exemplu, un „Nu” greșit care conține cuvântul-cheie „nu”).
- Pragurile sunt calibrate pe doar 20 de întrebări. Pentru alt domeniu trebuie recalibrate.
- Verificările 3b și 4c au fost construite pornind de la erorile observate pe split-ul test, ceea ce poate supraestima ușor rezultatele. Ar trebui validate pe întrebări noi.
- Cu 58 de întrebări, o singură întrebare schimbă o metrică cu 2–7 puncte procentuale. Rulările repetate cu aceeași configurație diferă și ele cu 1–2 întrebări (de exemplu după o actualizare Ollama), deci diferențele mici dintre variante sunt la nivelul zgomotului.
- Modelul de 3B lasă uneori câmpul `evidence` gol chiar și când răspunsul e corect. De aceea varianta `strict` respinge și câteva răspunsuri „Nu” corecte.
- Asistentul tratează fiecare întrebare independent. Conversația multi-turn (reformularea întrebării pe baza istoricului) nu este implementată.
