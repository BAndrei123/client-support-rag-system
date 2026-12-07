"""Reordonarea fragmentelor cu un cross-encoder (caseta „Reranking / Context selection”).

Rol:
    Retrieverul hibrid aduce ~20 de candidați, dar ordinea lor este aproximativă.
    Un cross-encoder citește ÎMPREUNĂ întrebarea și fiecare fragment și dă un scor de
    relevanță mult mai precis. Pe baza acestui scor:
        - fragmentele sunt reordonate (cele mai relevante ajung la LLM);
        - poarta de abținere poate elimina fragmentele sub pragul `tau_rerank`.

    Înlocuiește `reranker_fn` din `007_contextual.ipynb`, care cerea unui LLM să ordoneze
    fragmentele. Cross-encoderul este local, rapid, determinist și produce un scor numeric
    care poate fi comparat cu un prag.
"""
import numpy as np


class CrossEncoderReranker:
    """Învelitoare peste un model CrossEncoder din SentenceTransformers.

    Atribute:
        model_name: numele modelului (implicit `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`,
                    multilingv, antrenat pe MS MARCO tradus în mai multe limbi).
        _model:     modelul încărcat (rulează pe CPU).
    """

    def __init__(self, model_name: str):
        """Încarcă modelul (la prima rulare se descarcă de pe HuggingFace).

        Argumente:
            model_name: numele modelului cross-encoder.
        """
        # Import lazy: biblioteca se încarcă doar dacă profilul folosește reranking
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name, device="cpu", max_length=512)

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Calculează scorul de relevanță al fiecărui fragment față de întrebare.

        Pași:
            1. Formează perechi (întrebare, fragment) și le trece prin model.
            2. Aduce scorurile în intervalul [0, 1]: unele modele (bge-reranker) aplică deja
               funcția sigmoid, altele (mmarco) returnează valori brute (logits); în al doilea
               caz se aplică sigmoid aici. Astfel scorul poate fi comparat cu pragul `tau_rerank`.

        Argumente:
            query:    întrebarea.
            passages: textele fragmentelor.

        Returnează:
            Lista scorurilor (0 = irelevant, 1 = foarte relevant), în ordinea fragmentelor.
        """
        if not passages:
            return []

        # ---- Pasul 1: scorarea perechilor (întrebare, fragment) ----
        scores = np.asarray(
            self._model.predict([(query, p) for p in passages]), dtype=np.float64
        ).reshape(-1)

        # ---- Pasul 2: normalizarea în [0, 1] (sigmoid doar dacă modelul a dat logits) ----
        if scores.min() < 0.0 or scores.max() > 1.0:
            scores = 1.0 / (1.0 + np.exp(-scores))
        return scores.tolist()

    def rerank(self, query: str, hits: list[dict], text_fn) -> list[dict]:
        """Reordonează rezultatele retrieverului după scorul cross-encoderului.

        Pași:
            1. Extrage textul fiecărui fragment cu `text_fn` (în pipeline: textul cu context,
               ca modelul să știe și din ce document/secțiune provine fragmentul).
            2. Calculează scorurile și le salvează în `hit["scores"]["rerank"]`.
            3. Sortează descrescător după acest scor.

        Argumente:
            query:   întrebarea.
            hits:    rezultatele de la `Retriever.search` (câmpul "hits").
            text_fn: funcție fragment -> textul pe care îl citește cross-encoderul.

        Returnează:
            Aceleași rezultate, reordonate, fiecare având și scorul "rerank".
        """
        # ---- Pasul 1 + 2: scorarea și salvarea scorurilor ----
        scores = self.score(query, [text_fn(h["chunk"]) for h in hits])
        for h, s in zip(hits, scores):
            h["scores"]["rerank"] = s

        # ---- Pasul 3: reordonarea ----
        return sorted(hits, key=lambda h: h["scores"]["rerank"], reverse=True)
