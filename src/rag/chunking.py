"""Încărcarea bazei de cunoștințe, împărțirea în fragmente și contextual chunking.

Rol:
    Pregătește documentele magazinului pentru indexare:
        1. `load_kb`           – citește documentele Markdown din `data/kb/`;
        2. `chunk_documents`   – împarte fiecare document în fragmente (câte o secțiune `## `);
        3. `add_context`       – un LLM local scrie pentru fiecare fragment o propoziție care îl
                                 plasează în documentul din care provine (contextual chunking);
        4. `indexed_text`      – stabilește ce text ajunge efectiv în indexurile de căutare.

    `chunk_by_section` și `add_context` sunt portate din `007_contextual.ipynb`.
    `add_context` folosește acum un LLM local și un prompt în limba română.

De ce contextual chunking?
    O secțiune ca „## Preț și disponibilitate” nu spune, singură, despre ce produs este vorba.
    Adăugând în față „Din documentul «Laptop NovaBook Pro 14», secțiunea «Preț...»”,
    fragmentul devine găsibil și prin căutarea lexicală, și prin cea semantică.
"""
import re
from pathlib import Path


def load_kb(kb_dir: str) -> list[dict]:
    """Citește toate documentele Markdown din baza de cunoștințe.

    Pași:
        1. Parcurge, în ordine alfabetică, toate fișierele `*.md` din folder.
        2. Extrage titlul documentului din prima linie de forma `# Titlu`.
        3. Construiește câte un dicționar pentru fiecare document.

    Argumente:
        kb_dir: folderul cu documente (ex. `data/kb`).

    Returnează:
        Listă de dicționare {"doc_id": numele fișierului fără extensie,
                             "title": titlul documentului, "text": conținutul complet}.
    """
    docs = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        # ---- Pasul 1: citirea fișierului ----
        text = path.read_text(encoding="utf-8")

        # ---- Pasul 2: titlul este prima linie „# ...”; dacă lipsește, folosim numele fișierului ----
        m = re.match(r"#\s+(.+)", text)
        title = m.group(1).strip() if m else path.stem

        # ---- Pasul 3: înregistrarea documentului ----
        docs.append({"doc_id": path.stem, "title": title, "text": text})
    return docs


def chunk_by_section(document_text: str) -> list[str]:
    """Împarte textul unui document după titlurile de secțiune `## ` (identic cu 007).

    Argumente:
        document_text: textul complet al documentului Markdown.

    Returnează:
        Lista de bucăți de text. Prima bucată este partea dinaintea primei secțiuni
        (de obicei doar titlul `# ...`); următoarele încep cu titlul secțiunii (fără `## `).
    """
    pattern = r"\n## "
    return re.split(pattern, document_text)


def chunk_documents(docs: list[dict]) -> list[dict]:
    """Transformă documentele în fragmente (chunk-uri) gata de indexat.

    Regulă: un fragment = o secțiune `## ` dintr-un document. Partea dinaintea primei
    secțiuni (doar titlul `# ...`) este ignorată, pentru că nu conține informație utilă.

    Argumente:
        docs: documentele returnate de `load_kb`.

    Returnează:
        Listă de fragmente, fiecare de forma:
            {"id": "<doc_id>#<nr secțiune>",  ex. "politica_retur#1"
             "doc_id": ..., "title": titlul documentului, "section": titlul secțiunii,
             "text": "## <secțiune>\\n<conținut>",
             "context": ""  (completat ulterior de `add_context`)}
    """
    chunks = []
    for doc in docs:
        # ---- Pasul 1: împărțirea documentului pe secțiuni ----
        parts = chunk_by_section(doc["text"])

        # ---- Pasul 2: construirea fragmentelor (sărim peste parts[0] = titlul documentului) ----
        for i, part in enumerate(parts[1:], start=1):
            # Prima linie este titlul secțiunii, restul este conținutul ei
            heading, _, body = part.partition("\n")
            chunks.append(
                {
                    "id": f"{doc['doc_id']}#{i}",
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "section": heading.strip(),
                    "text": f"## {heading.strip()}\n{body.strip()}",
                    "context": "",
                }
            )
    return chunks


# Instrucțiunile de sistem pentru generarea contextului unui fragment
CONTEXT_SYSTEM = """Ajuți la indexarea documentelor unui magazin online. Pentru o secțiune dintr-un document
scrii O SINGURĂ propoziție scurtă (maximum 30 de cuvinte), în limba română, care descrie subiectul
secțiunii și pentru ce produs/politică este valabilă, folosind și sinonime utile la căutare.
NU copia textul secțiunii. Răspunde strict JSON: {"context": "<propoziția>"}"""

# Mesajul trimis LLM-ului: documentul întreg + secțiunea care trebuie plasată în context
CONTEXT_PROMPT = """Documentul original:
<document>
{source_text}
</document>

Secțiunea pe care vrem să o plasăm în context:
<chunk>
{text_chunk}
</chunk>

Titlul documentului: {title}
Scrie acum, în JSON, contextul pentru secțiunea de mai sus (despre ce este secțiunea, ce întrebări ale clienților acoperă)."""


def add_context(llm, text_chunk: str, source_text: str, title: str = "") -> str:
    """Generează textul de context pentru un fragment (contextual chunking).

    Față de 007, funcția returnează doar contextul (nu context + fragment), iar contextul
    începe mereu cu un prefix determinist „Din documentul «...», secțiunea «...».”,
    la care se adaugă descrierea generată de LLM.

    Pași:
        1. Construiește promptul (document complet + secțiune + titlu) și cere un JSON de la LLM.
        2. Extrage titlul secțiunii și construiește prefixul determinist.
        3. Verifică dacă răspunsul LLM-ului este util: dacă e gol, prea lung sau doar copiază
           textul secțiunii (problemă frecventă la modelele mici), se păstrează doar prefixul.
        4. Altfel, returnează prefixul urmat de descrierea generată.

    Argumente:
        llm:         instanță `LocalLLM`.
        text_chunk:  textul fragmentului (secțiunea).
        source_text: textul complet al documentului din care face parte fragmentul.
        title:       titlul documentului.

    Returnează:
        Textul de context (1–2 propoziții).
    """
    # ---- Pasul 1: cererea către LLM ----
    prompt = CONTEXT_PROMPT.format(source_text=source_text, text_chunk=text_chunk, title=title)
    out = llm.ask_json(prompt, system=CONTEXT_SYSTEM, temperature=0.0, max_tokens=120)
    ctx = str(out.get("context", "")).strip()

    # ---- Pasul 2: prefixul determinist (titlul documentului + titlul secțiunii) ----
    heading = text_chunk.split("\n", 1)[0].lstrip("# ").strip()
    body = text_chunk.split("\n", 1)[-1]
    prefix = f"Din documentul „{title}”, secțiunea „{heading}”."

    # ---- Pasul 3: filtrarea răspunsurilor inutile (gol, copiat din secțiune, prea lung) ----
    if not ctx or ctx.startswith("#") or len(ctx) > 450 or ctx[:60] in body:
        return prefix

    # ---- Pasul 4: prefix + descrierea generată ----
    return f"{prefix} {ctx}"


def indexed_text(chunk: dict, contextual: bool) -> str:
    """Stabilește textul care se indexează (în BM25 și în indexul vectorial) pentru un fragment.

    Argumente:
        chunk:      fragmentul.
        contextual: True = contextul generat se pune în fața textului (profilul „proposed”);
                    False = doar textul secțiunii (profilul „baseline”).

    Returnează:
        Textul de indexat.
    """
    if contextual and chunk.get("context"):
        return f"{chunk['context']}\n{chunk['text']}"
    return chunk["text"]
