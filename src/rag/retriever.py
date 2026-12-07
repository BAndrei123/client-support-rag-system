"""Retrieverul hibrid: combină căutarea lexicală și cea semantică (caseta „Hybrid retrieval”).

Rol:
    Interoghează în paralel mai multe indexuri (BM25 și/sau vector) și combină listele lor
    de rezultate într-un singur clasament, cu Reciprocal Rank Fusion (RRF):

        scor_RRF(fragment) = Σ peste indexuri  1 / (k_rrf + rangul fragmentului în acel index)

    Un fragment aflat sus în ambele liste primește scorul cel mai mare.

    Portat din `007_contextual.ipynb`, cu o diferență importantă: fiecare rezultat păstrează
    și scorurile BRUTE ale fiecărui index (similaritatea cosinus, scorul BM25). Scorul RRF
    depinde doar de ranguri și nu spune cât de relevant este fragmentul în termeni absoluți;
    primul rezultat are un scor RRF mare chiar dacă întrebarea nu are nicio legătură cu
    documentele. De aceea poarta de abținere (`guard.py`) folosește scorurile brute.
"""
from typing import Any, Callable, Dict, List


class Retriever:
    """Caută în mai multe indexuri și fuzionează rezultatele cu RRF.

    Atribute:
        _indexes: dicționar nume -> (index, funcție de transformare a întrebării).
                  Funcția este necesară pentru că indexurile primesc întrebarea în forme diferite:
                  BM25 primește textul, iar indexul vectorial primește embedding-ul întrebării.
    """

    def __init__(self, indexes: Dict[str, tuple[Any, Callable[[str], Any]]]):
        """Creează retrieverul.

        Argumente:
            indexes: ex. {"bm25": (bm25_index, lambda q: q),
                          "vector": (vector_index, embedder.embed_query)}

        Ridică:
            ValueError dacă nu este furnizat niciun index.
        """
        if not indexes:
            raise ValueError("At least one index must be provided")
        self._indexes = indexes

    def search(self, query_text: str, k: int = 5, k_candidates: int = 20, k_rrf: int = 60) -> dict:
        """Caută fragmentele relevante pentru o întrebare.

        Pași:
            1. Interoghează fiecare index și obține primii `k_candidates` candidați.
            2. Pentru fiecare fragment găsit, adună contribuția RRF a fiecărui index și
               memorează scorul brut și rangul din acel index.
            3. Sortează fragmentele după scorul RRF și păstrează primele `k`.
            4. Reține și scorul maxim al fiecărui index (folosit de poarta de retrieval).

        Argumente:
            query_text:   întrebarea utilizatorului.
            k:            câte fragmente se returnează după fuziune.
            k_candidates: câți candidați aduce fiecare index înainte de fuziune.
            k_rrf:        constanta RRF; valori mari reduc diferența dintre ranguri (uzual 60).

        Returnează:
            {"hits": listă de {"chunk": fragment, "rrf": scor RRF,
                               "scores": {nume_index: scor brut},
                               "ranks":  {nume_index: rang (de la 1)}},
             "top_scores": {nume_index: cel mai bun scor brut al acelui index}}
        """
        # ---- Pasul 1: interogarea fiecărui index ----
        per_index = {}
        for name, (index, to_query) in self._indexes.items():
            per_index[name] = index.search(to_query(query_text), k=k_candidates)

        # ---- Pasul 2: Reciprocal Rank Fusion + păstrarea scorurilor brute ----
        fused: Dict[str, dict] = {}
        for name, results in per_index.items():
            for rank, (doc, score) in enumerate(results, start=1):
                # Același fragment poate apărea în mai multe indexuri -> o singură intrare
                entry = fused.setdefault(
                    doc["id"], {"chunk": doc, "rrf": 0.0, "scores": {}, "ranks": {}}
                )
                entry["rrf"] += 1.0 / (k_rrf + rank)
                entry["scores"][name] = score
                entry["ranks"][name] = rank

        # ---- Pasul 3: clasamentul final după scorul RRF ----
        hits = sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)[:k]

        # ---- Pasul 4: scorul maxim al fiecărui index (semnal absolut pentru abținere) ----
        top_scores = {name: (res[0][1] if res else 0.0) for name, res in per_index.items()}

        return {"hits": hits, "top_scores": top_scores}
