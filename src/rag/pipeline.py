"""Pipeline-ul complet al asistentului, conform diagramei de arhitectură.

    User query
       ├─► BM25 Store (lexical)  ─┐
       └─► Vector Store (semantic)┴─► Hybrid retrieval (RRF) ─► Reranking / Context selection ─► LLM generation

Rol:
    Leagă toate componentele (indexuri, retriever, reranker, LLM, porți de abținere) și
    expune o singură metodă, `RAGPipeline.ask(întrebare)`, folosită de interfața de chat
    și de scripturile de evaluare.

Clase și funcții:
    - `Resources`     – încarcă o singură dată datele și modelele (scump: câteva secunde/GB RAM);
    - `RAGPipeline`   – o configurație a sistemului (un „profil” din config.yaml: baseline, proposed...);
    - `load_pipeline` – scurtătură care creează totul pentru un profil.
"""
import json
import time
from pathlib import Path

import numpy as np

from . import guard
from .chunking import indexed_text
from .config import load_config
from .generator import (
    generate,
    is_hidden_refusal,
    is_negative_answer,
    negation_on_topic,
    negation_supported,
    numbers_grounded,
    validate_citations,
)
from .indexes import BM25Index, VectorIndex, ro_tokenizer
from .retriever import Retriever


class Resources:
    """Datele și modelele încărcate o singură dată și partajate între profiluri.

    Rol:
        Încărcarea modelelor durează și consumă memorie. Când comparăm mai multe profiluri
        (baseline vs proposed), toate folosesc aceleași fragmente, embedding-uri și modele;
        `Resources` le încarcă o dată, iar fiecare `RAGPipeline` le refolosește.

    Atribute:
        cfg:      configurația.
        chunks:   fragmentele bazei de cunoștințe (din `data/index/chunks.json`).
        emb:      embedding-urile precalculate: emb[False] = fragmente simple,
                  emb[True] = fragmente cu context.
        embedder: modelul de embedding (pentru vectorizarea întrebărilor).
        llm:      modelul de limbaj local (Ollama).
        reranker: cross-encoderul (sau None dacă nu e necesar).
    """

    def __init__(self, cfg: dict, load_reranker: bool = True):
        """Încarcă indexul precalculat și modelele.

        Pași:
            1. Verifică existența indexului construit de `scripts/build_index.py`.
            2. Încarcă fragmentele și cele două seturi de embedding-uri.
            3. Încarcă modelul de embedding și conectează LLM-ul local.
            4. Încarcă, opțional, reranker-ul.

        Argumente:
            cfg:           configurația (de la `load_config`).
            load_reranker: False dacă niciun profil folosit nu are nevoie de reranking (economie de RAM).

        Ridică:
            FileNotFoundError dacă indexul nu a fost construit.
        """
        # Importuri lazy: modelele grele se încarcă doar când e nevoie
        from .embeddings import Embedder
        from .llm import LocalLLM

        self.cfg = cfg
        idx_dir = Path(cfg["paths"]["index_dir"])

        # ---- Pasul 1: verificarea indexului ----
        if not (idx_dir / "chunks.json").exists():
            raise FileNotFoundError("Indexul lipsește. Rulează întâi: python scripts/build_index.py")

        # ---- Pasul 2: fragmentele și embedding-urile precalculate ----
        with open(idx_dir / "chunks.json", "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.emb = {
            False: np.load(idx_dir / "emb_plain.npy"),  # fragmente fără context
            True: np.load(idx_dir / "emb_ctx.npy"),     # fragmente cu context (contextual chunking)
        }

        # ---- Pasul 3: modelul de embedding și LLM-ul ----
        self.embedder = Embedder(cfg["models"]["embedding"])
        self.llm = LocalLLM(cfg["models"]["llm"], cfg["models"]["ollama_host"])

        # ---- Pasul 4: reranker-ul (opțional) ----
        self.reranker = None
        if load_reranker:
            from .reranker import CrossEncoderReranker

            self.reranker = CrossEncoderReranker(cfg["models"]["reranker"])


class RAGPipeline:
    """O configurație completă a asistentului, care răspunde la întrebări.

    Rol:
        Construiește indexurile cerute de profil și execută, pentru fiecare întrebare,
        fluxul: retrieval -> reranking -> porți de abținere -> generare -> verificări.

    Profilul (din config.yaml) controlează:
        retrievers:        ["vector"] sau ["bm25", "vector"]
        contextual_chunks: indexare cu sau fără contextul generat de LLM
        rerank:            folosirea cross-encoderului
        gates:             activarea straturilor 1, 2 și 4 de abținere
                           (stratul 3, prin prompt, este mereu activ)

    Atribute:
        res:          resursele partajate.
        cfg:          configurația.
        profile_name: numele profilului (ex. "proposed").
        profile:      setările profilului.
        th:           pragurile de abținere.
        retriever:    retrieverul construit pentru acest profil.
    """

    def __init__(self, resources: Resources, profile: str = "proposed", thresholds=None):
        """Construiește indexurile pentru profilul ales.

        Pași:
            1. Citește setările profilului și pragurile.
            2. Dacă profilul folosește BM25, construiește indexul lexical.
            3. Dacă profilul folosește căutarea vectorială, construiește indexul semantic
               din embedding-urile precalculate (simple sau contextuale).
            4. Creează retrieverul hibrid peste indexurile construite.

        Argumente:
            resources:  resursele încărcate.
            profile:    numele profilului din config.yaml.
            thresholds: praguri explicite (opțional; implicit cele din configurație).
        """
        # ---- Pasul 1: setările profilului ----
        self.res = resources
        self.cfg = resources.cfg
        self.profile_name = profile
        self.profile = self.cfg["profiles"][profile]
        self.th = thresholds or guard.Thresholds.from_config(self.cfg)
        contextual = self.profile["contextual_chunks"]

        indexes = {}
        # ---- Pasul 2: indexul BM25 (primește întrebarea ca text) ----
        if "bm25" in self.profile["retrievers"]:
            bm25 = BM25Index()
            bm25.add_documents(
                resources.chunks, [indexed_text(c, contextual) for c in resources.chunks]
            )
            indexes["bm25"] = (bm25, lambda q: q)

        # ---- Pasul 3: indexul vectorial (primește embedding-ul întrebării) ----
        if "vector" in self.profile["retrievers"]:
            vec = VectorIndex()
            vec.add_documents(resources.chunks, resources.emb[contextual])
            indexes["vector"] = (vec, resources.embedder.embed_query)

        # ---- Pasul 4: retrieverul hibrid ----
        self.retriever = Retriever(indexes)

        # Rădăcinile cuvintelor din titluri (nume de produse/documente), folosite de stratul 4c
        # ca să separe subiectul întrebării de produsul despre care se întreabă
        self._entity_stems = {s for c in resources.chunks for s in ro_tokenizer(c["title"])}

    def _abstain(self, reason: str, result: dict) -> dict:
        """Completează rezultatul cu mesajul standard de abținere.

        Argumente:
            reason: codul motivului (ex. guard.LOW_RERANK).
            result: dicționarul rezultatului construit până în acel moment.

        Returnează:
            Rezultatul, cu answer = mesajul „Nu dispun de suficiente informații…”,
            abstained = True, motivul și explicația lui în română.
        """
        result.update(
            answer=self.cfg["abstention_message"].strip(),
            abstained=True,
            reason=reason,
            reason_text=guard.REASON_LABELS_RO[reason],
            citations=[],
        )
        return result

    def ask(self, question: str) -> dict:
        """Răspunde la o întrebare a clientului, cu surse, sau se abține.

        Pași:
            1. Retrieval hibrid (BM25 ‖ vector -> RRF): ~20 de candidați + scorurile maxime.
            2. Reranking cu cross-encoderul (dacă profilul îl folosește).
            3. Pregătirea rezultatului (clasament, scoruri, timpi).
            4. Stratul 1 – poarta de retrieval: abținere dacă nimic nu e suficient de apropiat.
            5. Stratul 2 – selecția contextului: abținere dacă niciun fragment nu atinge `tau_rerank`;
               altfel primele `k_context` fragmente în ordinea finală (RRF + reranker).
            6. Stratul 3 – generarea ancorată: LLM-ul răspunde din fragmente sau declară că nu poate.
            7. Stratul 4 – verificări: citări valide și numere prezente în fragmente.
            8. Răspunsul final, cu citările validate.

        Argumente:
            question: întrebarea clientului, în limbaj natural.

        Returnează:
            Dicționar cu:
                question, profile   – întrebarea și profilul folosit;
                answer              – răspunsul sau mesajul de abținere;
                abstained           – True dacă asistentul s-a abținut;
                reason, reason_text – motivul abținerii (None dacă a răspuns);
                citations           – id-urile fragmentelor citate;
                context             – fragmentele trimise LLM-ului (afișate ca „Surse”);
                ranked_ids          – clasamentul complet (pentru Recall@K);
                top_scores          – scorurile maxime vector / bm25 / rerank;
                timings             – durata fiecărei etape, în secunde.
        """
        r = self.cfg["retrieval"]
        t = {}
        t0 = time.perf_counter()

        # ---- Pasul 1: retrieval hibrid (BM25 ‖ vector -> RRF) ----
        res = self.retriever.search(
            question, k=r["k_candidates"], k_candidates=r["k_candidates"], k_rrf=r["k_rrf"]
        )
        hits, top_scores = res["hits"], res["top_scores"]
        t["retrieval"] = time.perf_counter() - t0

        # ---- Pasul 2: reranking cu cross-encoder ----
        # Cross-encoderul citește fragmentul împreună cu contextul lui (document + secțiune),
        # ca să știe, de exemplu, despre ce produs este o secțiune „Specificații tehnice”.
        if self.profile["rerank"] and self.res.reranker is not None:
            t1 = time.perf_counter()
            rrf_rank = {h["chunk"]["id"]: i for i, h in enumerate(hits, 1)}
            hits = self.res.reranker.rerank(question, hits, lambda c: indexed_text(c, True))
            # Fuziunea clasamentelor: cross-encoderul mic (mmarco) retrogradează uneori fragmentul
            # corect (ex. „Metode de livrare și costuri”, locul 1 la căutarea vectorială, ajungea
            # pe locul 7-17 după reranking). Ordinea finală combină locul din RRF cu locul dat de
            # reranker, la fel ca RRF, astfel încât niciunul dintre ele nu decide singur.
            k_fuse = r.get("rerank_fusion_k")
            if k_fuse:
                for i, h in enumerate(hits, 1):
                    h["scores"]["fused"] = 1.0 / (k_fuse + rrf_rank[h["chunk"]["id"]]) + 1.0 / (k_fuse + i)
                hits = sorted(hits, key=lambda h: h["scores"]["fused"], reverse=True)
            t["rerank"] = time.perf_counter() - t1

        # ---- Pasul 3: structura rezultatului ----
        result = {
            "question": question,
            "profile": self.profile_name,
            "ranked_ids": [h["chunk"]["id"] for h in hits],
            # scorul maxim de reranking (după fuziune, primul fragment nu îl are neapărat pe cel mai mare)
            "top_scores": {
                **top_scores,
                "rerank": max((h["scores"]["rerank"] for h in hits if "rerank" in h["scores"]), default=None),
            },
            "context": [],
            "timings": t,
        }
        gates = self.profile["gates"]

        # ---- Pasul 4: stratul 1 – poarta de retrieval ----
        if gates and not guard.retrieval_gate(top_scores, self.th):
            t["total"] = time.perf_counter() - t0
            return self._abstain(guard.LOW_RETRIEVAL, result)

        # ---- Pasul 5: stratul 2 – selecția contextului ----
        if gates:
            selected = guard.select_context(hits, self.th, r["k_context"])
            if not selected:
                # Afișăm totuși fragmentele analizate, ca utilizatorul să vadă de ce s-a abținut
                result["context"] = [_ctx(h) for h in hits[: r["k_context"]]]
                t["total"] = time.perf_counter() - t0
                return self._abstain(guard.LOW_RERANK, result)
        else:
            # Fără porți: primele k_context fragmente, indiferent de scor
            selected = hits[: r["k_context"]]
        result["context"] = [_ctx(h) for h in selected]

        # ---- Pasul 6: stratul 3 – generarea ancorată ----
        t2 = time.perf_counter()
        gen = generate(self.res.llm, question, [h["chunk"] for h in selected])
        t["generation"] = time.perf_counter() - t2
        t["total"] = time.perf_counter() - t0
        result["llm_raw"] = gen["raw"]
        result["evidence"] = gen["evidence"]

        if not gen["answerable"] or not gen["answer"]:
            return self._abstain(guard.LLM_UNANSWERABLE, result)
        # Stratul 3b: refuz „deghizat” („nu este menționat în fragmente”). Este o interpretare a
        # ce a spus modelul, nu o poartă suplimentară, deci se aplică în toate profilurile.
        if is_hidden_refusal(gen["answer"]):
            return self._abstain(guard.HIDDEN_REFUSAL, result)

        # ---- Pasul 7: stratul 4 – verificarea citărilor, a numerelor și a negațiilor ----
        selected_chunks = [h["chunk"] for h in selected]
        allowed = [c["id"] for c in selected_chunks]
        titles = {c["id"]: c["title"] for c in selected_chunks}
        valid = validate_citations(gen["citations"], allowed, titles)
        if gates and not valid:
            return self._abstain(guard.INVALID_CITATIONS, result)
        if gates and not numbers_grounded(gen["answer"], selected_chunks):
            return self._abstain(guard.UNGROUNDED_NUMBERS, result)
        # Stratul 4c: un „Nu, …” trebuie susținut de o negație din documente.
        #   strict  – doar citatul copiat de model ("evidence");
        #   lenient – citatul SAU un fragment care neagă ceva despre subiectul întrebării.
        neg_mode = self.profile.get("negation_check", "lenient")
        if gates and neg_mode != "off" and is_negative_answer(gen["answer"]):
            supported = negation_supported(gen["evidence"], selected_chunks) or (
                neg_mode == "lenient"
                and negation_on_topic(question, selected_chunks, self._entity_stems)
            )
            if not supported:
                return self._abstain(guard.UNSUPPORTED_NEGATION, result)

        # ---- Pasul 8: răspunsul final ----
        result.update(
            answer=gen["answer"], abstained=False, reason=None, reason_text=None, citations=valid
        )
        return result


def _ctx(hit: dict) -> dict:
    """Transformă un rezultat intern într-o „sursă” afișabilă (interfață, evaluare).

    Argumente:
        hit: un element din lista de rezultate a retrieverului/reranker-ului.

    Returnează:
        {"id", "doc_id", "title", "section", "text", "scores"} cu scorurile rotunjite.
    """
    c = hit["chunk"]
    return {
        "id": c["id"],
        "doc_id": c["doc_id"],
        "title": c["title"],
        "section": c["section"],
        "text": c["text"],
        "scores": {k: round(float(v), 4) for k, v in hit["scores"].items()},
    }


def load_pipeline(profile: str = "proposed", config_path=None) -> RAGPipeline:
    """Scurtătură: încarcă configurația și resursele și creează pipeline-ul pentru un profil.

    Reranker-ul se încarcă doar dacă profilul îl folosește.

    Argumente:
        profile:     numele profilului din config.yaml.
        config_path: cale către un fișier de configurare alternativ (opțional).

    Returnează:
        Instanța `RAGPipeline`, gata de folosit: `load_pipeline().ask("...")`.
    """
    cfg = load_config(config_path)
    needs_rr = cfg["profiles"][profile]["rerank"]
    return RAGPipeline(Resources(cfg, load_reranker=needs_rr), profile)
