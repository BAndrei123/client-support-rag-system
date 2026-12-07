"""Indexurile de căutare: VectorIndex (semantic) și BM25Index (lexical).

Rol:
    Corespund celor două ramuri din diagrama arhitecturii:
        - „Vector Store (Semantic Search)” -> `VectorIndex`
        - „BM25 Store (Lexical Search)”    -> `BM25Index`
    Ambele primesc fragmentele bazei de cunoștințe și, pentru o întrebare, întorc cele mai
    potrivite fragmente împreună cu un scor.

    Clasele sunt portate din `007_contextual.ipynb`, cu următoarele diferențe:
        - VectorIndex folosește numpy (produs scalar pe vectori normalizați) și returnează
          SIMILARITATEA cosinus (mai mare = mai bine), nu distanța;
        - BM25Index returnează scorul BM25 BRUT (mai mare = mai bine), nu exp(-0.1*scor);
          scorurile absolute sunt necesare pentru poarta de abținere (guard.py);
        - tokenizer adaptat limbii române (diacritice, cuvinte de legătură, stemming simplu).
"""
import math
import re
import unicodedata
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Cuvinte foarte frecvente în română (fără diacritice) care nu ajută la căutare
RO_STOPWORDS = set(
    """a ai al ale alt am ar are as asa au ca care ce cel cea cei cele cu cum da dar de
    deci din dupa e ea ei el ele este eu fi fie fost i iar il in incat insa intr intre
    la le li lor lui m ma mai mi ne nici nu o or ori pe pentru prin sa se si sunt sau
    te tu un una unei unor unui va vor voi ul ului lea""".split()
)

# Lungimea la care se trunchiază cuvintele (stemming simplu pentru română)
STEM_LEN = 5


def normalize_ro(text: str) -> str:
    """Normalizează un text în limba română pentru comparații.

    Pași:
        1. Litere mici și unificarea variantelor de diacritice (ş/ș, ţ/ț).
        2. Descompunerea caracterelor accentuate (ex. „ă” -> „a” + semn diacritic).
        3. Eliminarea semnelor diacritice.

    Exemplu: „Garanție ŞI Retur” -> „garantie si retur”.

    Argumente:
        text: textul original.

    Returnează:
        Textul normalizat.
    """
    # ---- Pasul 1: litere mici + unificarea diacriticelor cu sedilă / virgulă ----
    text = text.lower().replace("ş", "ș").replace("ţ", "ț")
    # ---- Pasul 2: descompunerea Unicode (NFKD) ----
    text = unicodedata.normalize("NFKD", text)
    # ---- Pasul 3: eliminarea semnelor diacritice ----
    return "".join(c for c in text if not unicodedata.combining(c))


def ro_tokenizer(text: str) -> List[str]:
    """Împarte un text în tokeni (cuvinte) pentru BM25.

    Pași:
        1. Normalizare (litere mici, fără diacritice).
        2. Lipirea numerelor cu separatori („6.499” -> „6499”), ca prețurile să se potrivească.
        3. Împărțirea în cuvinte după orice caracter care nu e literă sau cifră.
        4. Eliminarea cuvintelor de legătură și trunchierea la `STEM_LEN` caractere
           (stemming simplu: „livrati”/„livrare” -> „livra”, „garantie”/„garantia” -> „garan”).

    Argumente:
        text: textul de tokenizat.

    Returnează:
        Lista de tokeni.
    """
    # ---- Pasul 1: normalizare ----
    text = normalize_ro(text)
    # ---- Pasul 2: 6.499 -> 6499 ----
    text = re.sub(r"(?<=\d)[.,](?=\d)", "", text)
    # ---- Pasul 3: împărțirea în cuvinte ----
    tokens = re.split(r"\W+", text)
    # ---- Pasul 4: fără stopwords + stemming prin trunchiere ----
    return [t[:STEM_LEN] for t in tokens if t and t not in RO_STOPWORDS]


class VectorIndex:
    """Index pentru căutare semantică (după sens), pe baza embedding-urilor.

    Rol:
        Păstrează câte un vector pentru fiecare fragment și, pentru o întrebare vectorizată,
        întoarce fragmentele cu cea mai mare similaritate cosinus.

    Atribute:
        documents: fragmentele indexate (în aceeași ordine ca rândurile matricei).
        _matrix:   matricea de embedding-uri (număr_fragmente x dimensiune), vectori normalizați.
    """

    def __init__(self):
        """Creează un index gol."""
        self.documents: List[Dict[str, Any]] = []
        self._matrix: Optional[np.ndarray] = None

    def add_documents(self, documents: List[Dict[str, Any]], vectors: np.ndarray):
        """Adaugă fragmente și embedding-urile lor (calculate în prealabil de `Embedder`).

        Argumente:
            documents: fragmentele.
            vectors:   embedding-urile, câte un rând pentru fiecare fragment, în aceeași ordine.

        Ridică:
            ValueError dacă numărul de fragmente diferă de numărul de vectori.
        """
        # ---- Pasul 1: verificarea corespondenței fragment <-> vector ----
        if len(documents) != len(vectors):
            raise ValueError("documents și vectors trebuie să aibă aceeași lungime")

        # ---- Pasul 2: adăugarea fragmentelor și a vectorilor (lipire sub matricea existentă) ----
        self.documents.extend(documents)
        vectors = np.asarray(vectors, dtype=np.float32)
        self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])

    def search(self, query_vector: np.ndarray, k: int = 1) -> List[Tuple[Dict[str, Any], float]]:
        """Caută cele mai apropiate `k` fragmente de vectorul întrebării.

        Pași:
            1. Normalizează vectorul întrebării (lungime 1).
            2. Calculează similaritatea cosinus cu toate fragmentele printr-un singur
               produs matrice-vector (vectorii fragmentelor sunt deja normalizați).
            3. Sortează descrescător și păstrează primele `k`.

        Argumente:
            query_vector: embedding-ul întrebării (de la `Embedder.embed_query`).
            k:            numărul de rezultate dorite.

        Returnează:
            Listă de perechi (fragment, similaritate cosinus), de la cel mai apropiat.
        """
        if self._matrix is None or k <= 0:
            return []

        # ---- Pasul 1: normalizarea întrebării ----
        q = np.asarray(query_vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-12)

        # ---- Pasul 2: similaritate cosinus = produs scalar între vectori normalizați ----
        sims = self._matrix @ q

        # ---- Pasul 3: primele k rezultate, în ordine descrescătoare ----
        order = np.argsort(-sims)[:k]
        return [(self.documents[i], float(sims[i])) for i in order]

    def __len__(self):
        """Numărul de fragmente din index."""
        return len(self.documents)


class BM25Index:
    """Index pentru căutare lexicală (după cuvinte comune), cu algoritmul BM25.

    Rol:
        Găsește fragmentele care conțin cuvintele din întrebare, dând importanță mai mare
        cuvintelor rare (IDF) și ajustând după lungimea fragmentului. Este util pentru
        termeni exacți: coduri de produs, nume (NovaBook, PayPal), cifre.

    Formula pentru un cuvânt t din întrebare și un fragment d:
        scor = IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / lungime_medie))
    unde tf = de câte ori apare t în d.

    Atribute:
        documents:       fragmentele indexate.
        _corpus_tokens:  tokenii fiecărui fragment.
        _doc_len:        numărul de tokeni al fiecărui fragment.
        _doc_freqs:      în câte fragmente apare fiecare token (pentru IDF).
        _avg_doc_len:    lungimea medie a fragmentelor.
        _idf:            valoarea IDF a fiecărui token.
        _index_built:    True dacă statisticile (IDF, lungime medie) sunt actualizate.
        k1, b:           parametrii BM25 (saturația frecvenței, normalizarea după lungime).
        _tokenizer:      funcția de tokenizare (implicit `ro_tokenizer`).
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
    ):
        """Creează un index BM25 gol.

        Argumente:
            k1:        cât de repede „se saturează” importanța repetării unui cuvânt (uzual 1.2–2.0).
            b:         cât de mult se penalizează fragmentele lungi (0 = deloc, 1 = complet).
            tokenizer: funcție text -> listă de tokeni; implicit tokenizerul pentru română.
        """
        self.documents: List[Dict[str, Any]] = []
        self._corpus_tokens: List[List[str]] = []
        self._doc_len: List[int] = []
        self._doc_freqs: Dict[str, int] = {}
        self._avg_doc_len = 0.0
        self._idf: Dict[str, float] = {}
        self._index_built = False
        self.k1, self.b = k1, b
        self._tokenizer = tokenizer or ro_tokenizer

    def add_documents(self, documents: List[Dict[str, Any]], texts: List[str]):
        """Adaugă fragmente în index.

        Pentru fiecare fragment:
            1. îl tokenizează;
            2. memorează tokenii și lungimea;
            3. actualizează frecvența de document a fiecărui token distinct.
        La final marchează indexul ca neconstruit (IDF trebuie recalculat).

        Argumente:
            documents: fragmentele.
            texts:     textele de indexat (aceeași ordine; pot include contextul generat).
        """
        for doc, text in zip(documents, texts):
            # ---- Pasul 1: tokenizare ----
            tokens = self._tokenizer(text)

            # ---- Pasul 2: memorarea fragmentului, a tokenilor și a lungimii ----
            self.documents.append(doc)
            self._corpus_tokens.append(tokens)
            self._doc_len.append(len(tokens))

            # ---- Pasul 3: frecvența de document (fiecare token numărat o singură dată per fragment) ----
            for tok in set(tokens):
                self._doc_freqs[tok] = self._doc_freqs.get(tok, 0) + 1

        # Statisticile globale trebuie recalculate la următoarea căutare
        self._index_built = False

    def _build_index(self):
        """Calculează statisticile globale: lungimea medie a fragmentelor și IDF-ul fiecărui token.

        IDF(t) = ln((N - df + 0.5) / (df + 0.5) + 1), unde N = numărul de fragmente
        și df = în câte fragmente apare t. Cuvintele rare primesc IDF mare.
        """
        n = len(self.documents)
        # ---- Pasul 1: lungimea medie ----
        self._avg_doc_len = sum(self._doc_len) / n if n else 0.0
        # ---- Pasul 2: IDF pentru fiecare token ----
        self._idf = {
            term: math.log(((n - freq + 0.5) / (freq + 0.5)) + 1)
            for term, freq in self._doc_freqs.items()
        }
        self._index_built = True

    def _score(self, query_tokens: List[str], i: int) -> float:
        """Calculează scorul BM25 al fragmentului `i` pentru tokenii întrebării.

        Argumente:
            query_tokens: tokenii întrebării.
            i:            poziția fragmentului în index.

        Returnează:
            Scorul BM25 brut (0 dacă niciun cuvânt nu se potrivește).
        """
        counts = Counter(self._corpus_tokens[i])  # de câte ori apare fiecare token în fragment
        dl = self._doc_len[i]
        score = 0.0
        for tok in query_tokens:
            # Tokenii care nu apar nicăieri în corpus nu contribuie
            if tok not in self._idf:
                continue
            tf = counts.get(tok, 0)
            # Numărătorul: importanța cuvântului (IDF) x frecvența lui în fragment
            num = self._idf[tok] * tf * (self.k1 + 1)
            # Numitorul: saturația frecvenței + normalizarea după lungimea fragmentului
            den = tf + self.k1 * (1 - self.b + self.b * dl / self._avg_doc_len)
            score += num / (den + 1e-9)
        return score

    def search(self, query: str, k: int = 1) -> List[Tuple[Dict[str, Any], float]]:
        """Caută cele mai potrivite `k` fragmente pentru o întrebare.

        Pași:
            1. Construiește statisticile indexului, dacă e nevoie.
            2. Tokenizează întrebarea.
            3. Calculează scorul BM25 pentru fiecare fragment și elimină scorurile nule.
            4. Sortează descrescător și păstrează primele `k`.

        Argumente:
            query: întrebarea, ca text.
            k:     numărul de rezultate dorite.

        Returnează:
            Listă de perechi (fragment, scor BM25 brut), de la cel mai bun.
        """
        if not self.documents or k <= 0:
            return []

        # ---- Pasul 1: statisticile globale ----
        if not self._index_built:
            self._build_index()

        # ---- Pasul 2: tokenizarea întrebării ----
        q_tokens = self._tokenizer(query)
        if not q_tokens:
            return []

        # ---- Pasul 3: scorarea tuturor fragmentelor ----
        scored = [(self._score(q_tokens, i), self.documents[i]) for i in range(len(self.documents))]
        scored = [(s, d) for s, d in scored if s > 1e-9]

        # ---- Pasul 4: sortare și primele k ----
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(d, s) for s, d in scored[:k]]

    def __len__(self):
        """Numărul de fragmente din index."""
        return len(self.documents)
