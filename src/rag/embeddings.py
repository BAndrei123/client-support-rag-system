"""Generarea embedding-urilor (reprezentări vectoriale ale textului).

Rol:
    Transformă fragmentele din baza de cunoștințe și întrebările utilizatorilor în vectori
    numerici. Doi vectori apropiați (similaritate cosinus mare) înseamnă texte cu sens apropiat;
    pe asta se bazează căutarea semantică din `VectorIndex`.

    Înlocuiește clientul VoyageAI din `007_contextual.ipynb` cu un model local
    SentenceTransformers multilingv (`intfloat/multilingual-e5-base`), care înțelege limba română.
"""
import numpy as np


class Embedder:
    """Încarcă un model SentenceTransformers și produce embedding-uri normalizate.

    Rol:
        - `embed_passages`: vectorizează fragmentele din baza de cunoștințe (la indexare);
        - `embed_query`:    vectorizează întrebarea utilizatorului (la fiecare căutare).

    Observație:
        Modelele din familia E5 au fost antrenate cu prefixe diferite pentru întrebări
        („query: ”) și pentru documente („passage: ”). Fără aceste prefixe calitatea
        căutării scade, de aceea ele se adaugă automat când modelul este de tip E5.

    Atribute:
        model_name: numele modelului de pe HuggingFace.
        _model:     modelul SentenceTransformer încărcat (rulează pe CPU).
        _e5:        True dacă modelul este de tip E5 (necesită prefixe).
    """

    def __init__(self, model_name: str):
        """Încarcă modelul de embedding (la prima rulare se descarcă de pe HuggingFace).

        Argumente:
            model_name: numele modelului, ex. "intfloat/multilingual-e5-base".
        """
        # Importul este făcut aici (lazy) pentru că încărcarea bibliotecii durează câteva secunde
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._e5 = "e5" in model_name.lower()

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Codifică o listă de texte în vectori normalizați (lungime 1).

        Normalizarea face ca produsul scalar dintre doi vectori să fie egal cu
        similaritatea cosinus, ceea ce simplifică și accelerează căutarea.

        Argumente:
            texts: textele de codificat.

        Returnează:
            Matrice numpy de forma (număr_texte, dimensiune_embedding), tip float32.
        """
        return self._model.encode(
            texts, normalize_embeddings=True, batch_size=16, convert_to_numpy=True
        ).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Vectorizează fragmentele din baza de cunoștințe.

        Argumente:
            texts: textele fragmentelor (eventual cu contextul generat de LLM în față).

        Returnează:
            Matricea de embedding-uri, câte un rând pentru fiecare fragment.
        """
        # Prefixul „passage: ” este cerut de modelele E5 pentru documente
        if self._e5:
            texts = [f"passage: {t}" for t in texts]
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        """Vectorizează întrebarea utilizatorului.

        Argumente:
            text: întrebarea, în limbaj natural.

        Returnează:
            Un singur vector (numpy, 1 dimensiune).
        """
        # Prefixul „query: ” este cerut de modelele E5 pentru întrebări
        if self._e5:
            text = f"query: {text}"
        return self._encode([text])[0]
