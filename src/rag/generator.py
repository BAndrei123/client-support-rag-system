"""Generarea răspunsului cu surse și verificările care o urmează (caseta „LLM generation”).

Rol:
    - `generate`            – trimite LLM-ului întrebarea și fragmentele selectate și primește un
                              răspuns structurat (JSON) cu citări; LLM-ul poate declara singur că
                              fragmentele nu conțin răspunsul (stratul 3 al abținerii);
    - `validate_citations`  – păstrează doar citările către fragmente furnizate efectiv (stratul 4);
    - `numbers_grounded`    – verifică dacă toate numerele din răspuns apar în fragmente (stratul 4b).
"""
import re

from .indexes import normalize_ro, ro_tokenizer

# Instrucțiunile date LLM-ului. Regulile 2-3 cer abținerea, regula 4 previne refuzul greșit
# al răspunsurilor negative care EXISTĂ în documente (ex. „nu acceptăm PayPal”).
SYSTEM_PROMPT = """Ești asistentul de suport clienți al magazinului online TechNova.
Reguli stricte:
1. Răspunzi DOAR pe baza fragmentelor primite între tag-urile <fragment>. Nu folosi cunoștințe generale.
2. Dacă fragmentele nu conțin informația necesară pentru a răspunde complet și sigur la întrebare,
   NU ghici și NU inventa: setează "answerable": false.
3. Dacă întrebarea se referă la un produs, o țară, un serviciu sau o opțiune care NU apare în fragmente,
   setează "answerable": false.
4. ATENȚIE: dacă fragmentele spun explicit că ceva NU este oferit, acceptat, inclus, acoperit sau livrat
   (de exemplu „nu acceptă PayPal”, „nu este acoperit de garanție”, livrare „doar în” anumite țări),
   aceasta ESTE o informație din documente: setează "answerable": true și răspunde cu „Nu, …”.
   Copiază propoziția cu negația, cuvânt cu cuvânt, în "evidence" și citează fragmentul.
5. Dar LIPSA unei informații NU înseamnă „nu”: dacă niciun fragment nu vorbește despre lucrul întrebat,
   setează "answerable": false. Negația din "evidence" trebuie să fie despre exact ce s-a întrebat,
   nu despre alt subiect din fragmente.
6. În "citations" pune valoarea exactă a atributului id al fragmentelor din care ai luat informația
   (nu titlul documentului și nu id-uri care nu apar mai sus).
7. Răspunde în limba română, concis (1-4 propoziții).

Procedează așa: mai întâi copiază în câmpul "evidence" propoziția exactă din fragmente care răspunde
la întrebare (sau șir gol dacă nu există), apoi decide "answerable" pe baza ei. Dacă "evidence" este gol,
"answerable" trebuie să fie false.

Răspunde STRICT în format JSON:
{"evidence": "<citat exact din fragmente sau șir gol>", "answerable": true/false,
 "answer": "<răspunsul sau șir gol>", "citations": ["<id fragment>", ...]}"""


def format_fragment(chunk: dict) -> str:
    """Formatează un fragment pentru prompt, cu id-ul pe care LLM-ul trebuie să îl citeze.

    Argumente:
        chunk: fragmentul.

    Returnează:
        Text de forma: <fragment id="politica_retur#1"> Document: ... </fragment>
    """
    return (
        f'<fragment id="{chunk["id"]}">\n'
        f'Document: {chunk["title"]}\n{chunk["text"]}\n</fragment>'
    )


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Construiește mesajul utilizatorului: fragmentele selectate + întrebarea clientului.

    Argumente:
        question: întrebarea clientului.
        chunks:   fragmentele selectate de pipeline.

    Returnează:
        Textul complet trimis LLM-ului.
    """
    fragments = "\n\n".join(format_fragment(c) for c in chunks)
    return f"Fragmente din baza de cunoștințe:\n{fragments}\n\nÎntrebarea clientului: {question}"


def generate(llm, question: str, chunks: list[dict]) -> dict:
    """Generează răspunsul ancorat în fragmente (stratul 3 al abținerii).

    Pași:
        1. Dacă nu există fragmente, răspunsul este direct „nu se poate răspunde”.
        2. Trimite promptul și cere un răspuns JSON.
        3. Curăță câmpurile: modelele mici pot întoarce "true" ca text sau o singură citare
           ca șir în loc de listă; acestea sunt aduse la tipurile corecte.

    Argumente:
        llm:      instanță `LocalLLM`.
        question: întrebarea clientului.
        chunks:   fragmentele selectate.

    Returnează:
        {"answerable": bool, "answer": str, "citations": [id-uri],
         "evidence": citatul invocat de model, "raw": JSON-ul brut primit}
    """
    # ---- Pasul 1: fără context nu avem ce răspunde ----
    if not chunks:
        return {"answerable": False, "answer": "", "citations": [], "evidence": "", "raw": {}}

    # ---- Pasul 2: apelul către LLM ----
    out = llm.ask_json(build_prompt(question, chunks), system=SYSTEM_PROMPT)

    # ---- Pasul 3: normalizarea câmpurilor ----
    answerable = out.get("answerable")
    if isinstance(answerable, str):  # ex. "true" / "da" în loc de true
        answerable = answerable.strip().lower() in ("true", "da", "yes")
    citations = out.get("citations") or []
    if isinstance(citations, str):   # o singură citare dată ca text
        citations = [citations]

    return {
        "answerable": bool(answerable),
        "answer": str(out.get("answer") or "").strip(),
        "citations": [str(c).strip() for c in citations],
        "evidence": str(out.get("evidence") or "").strip(),
        "raw": out,
    }


def _key(text: str) -> str:
    """Cheie de comparare pentru citări: fără diacritice, litere mici, doar litere și cifre.

    „Politica_livrare” și „politica livrare” devin amândouă „politicalivrare”.
    """
    return re.sub(r"[^a-z0-9]+", "", normalize_ro(text))


def validate_citations(
    citations: list[str], allowed_ids: list[str], titles: dict[str, str] | None = None
) -> list[str]:
    """Stratul 4: păstrează doar citările care corespund fragmentelor furnizate efectiv LLM-ului.

    Un model mic citează adesea corect ca sens, dar în altă formă decât id-ul exact:
    „Politica_livrare#3” (majusculă), „Politica de retur#6” (titlul documentului în loc de id)
    sau „politica_retur” (fără numărul secțiunii). Citările inventate (documente care nu au
    fost trimise în prompt) sunt în continuare respinse.

    Pași:
        1. Curăță fiecare citare (spații, ghilimele, paranteze).
        2. Dacă este exact un id permis, o păstrează.
        3. Altfel, separă partea de document de numărul secțiunii („#n”) și caută documentele
           permise care se potrivesc, după id sau după titlu, ignorând majusculele, diacriticele
           și separatorii.
        4. Dintre fragmentele acelui document, preferă secțiunea citată; altfel primul fragment.
        5. Elimină duplicatele, păstrând ordinea.

    Argumente:
        citations:   citările întoarse de LLM.
        allowed_ids: id-urile fragmentelor trimise efectiv în prompt.
        titles:      opțional, id fragment -> titlul documentului (pentru citările după titlu).

    Returnează:
        Lista citărilor valide (poate fi goală -> răspunsul va fi respins de pipeline).
    """
    allowed = set(allowed_ids)
    titles = titles or {}
    valid = []
    for c in citations:
        # ---- Pasul 1: curățare ----
        c = c.strip().strip("\"'[]„”")
        # ---- Pasul 2: potrivire exactă ----
        if c in allowed:
            valid.append(c)
            continue
        # ---- Pasul 3: potrivire tolerantă pe document (id sau titlu) ----
        doc_part, _, section = c.partition("#")
        kdoc = _key(doc_part)
        if not kdoc:
            continue

        def same_doc(a: str) -> bool:
            if _key(a.split("#")[0]) == kdoc:
                return True
            kt = _key(titles.get(a, ""))
            return bool(kt) and (kt == kdoc or (len(kdoc) >= 6 and kt.startswith(kdoc)))

        matches = [a for a in allowed_ids if same_doc(a)]
        # ---- Pasul 4: preferă secțiunea citată ----
        exact_section = [a for a in matches if a.split("#")[-1] == section.strip()]
        valid.extend((exact_section or matches)[:1])
    # ---- Pasul 5: fără duplicate ----
    return list(dict.fromkeys(valid))


# Formulări prin care modelul spune, de fapt, că nu știe, deși a marcat answerable=true
# (ex. „Campania de Crăciun nu este menționată în fragmente”). Textul este comparat
# după normalizare (litere mici, fără diacritice).
_HIDDEN_REFUSAL_PATTERNS = [
    r"\bnu (este|e|sunt|a fost|au fost) (mentionat|precizat|specificat|indicat|prezentat|detaliat)",
    r"\bnu (se )?(mentioneaza|precizeaza|specifica|indica|spune|spun|contine|contin|prezinta|descrie)\b",
    r"\bnu (are|au|avem|am|exista|sunt|contine|contin|ofera|ofer|dispun\w*|gasesc|am gasit)( de)? "
    r"(suficiente |nicio |niciun |alte )?(informati|date|detalii|specificati|mentiun)",
    r"\bacoperit de informati",
    r"\b(fragmentele|documentele|fragmentul|documentul) (furnizate?|date|disponibile?|oferite?|magazinului|primite)? ?nu\b",
    r"\b(in|din) (fragmente|documente|fragmentele|documentele)( furnizate| date| disponibile)?\b",
]


def is_hidden_refusal(answer: str) -> bool:
    """Stratul 3b: detectează un refuz „deghizat” în răspuns.

    Modelele mici marchează uneori answerable=true, dar răspunsul spune de fapt că informația
    lipsește („nu este menționat în fragmente”, „documentele nu indică…”). Un astfel de răspuns
    nu informează clientul, deci este tratat ca abținere.

    Argumente:
        answer: răspunsul generat.

    Returnează:
        True dacă răspunsul conține o formulare de tip „nu am informații”.
    """
    text = normalize_ro(answer)
    return any(re.search(p, text) for p in _HIDDEN_REFUSAL_PATTERNS)


_NEGATION = r"\b(nu|doar|numai|exclusiv|fara|nici|niciun|nicio|exclus\w*)\b"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_ro(text))


def is_negative_answer(answer: str) -> bool:
    """True dacă răspunsul este de tipul „Nu, …”."""
    return re.match(r"\s*nu\b", normalize_ro(answer)) is not None


def negation_supported(evidence: str, chunks: list[dict]) -> bool:
    """Stratul 4c: un răspuns „Nu, …” trebuie susținut de o negație explicită din fragmente.

    Regula 4 din prompt cere ca modelul să copieze în "evidence" propoziția care neagă sau
    limitează exact lucrul întrebat. Aici se verifică determinist că:
        1. "evidence" nu este gol (cel puțin 3 cuvinte);
        2. "evidence" provine din fragmentele trimise (cel puțin 80% din cuvinte se regăsesc
           în fragmente, ca să tolereze mici diferențe de copiere);
        3. "evidence" conține o negație sau o restricție („nu”, „doar”, „numai”, „fără”…).

    Argumente:
        evidence: citatul invocat de model.
        chunks:   fragmentele trimise LLM-ului.

    Returnează:
        True dacă negația este susținută de documente.
    """
    ev_words = _words(evidence)
    if len(ev_words) < 3:
        return False
    ctx_words = set(_words(" ".join(c["text"] for c in chunks)))
    overlap = sum(w in ctx_words for w in ev_words) / len(ev_words)
    return overlap >= 0.8 and re.search(_NEGATION, " ".join(ev_words)) is not None


# Cuvinte din întrebare care nu spun nimic despre subiect („Cât…”, „Pot…”, „Aveți…”)
_QUESTION_WORDS = {
    "cat", "cate", "cati", "pot", "poate", "putem", "aveti", "avem", "faceti", "exist",
    "vreau", "prime", "vine", "sunt", "este", "care", "unde", "cand",
}


def negation_on_topic(question: str, chunks: list[dict], entity_stems: set[str]) -> bool:
    """Stratul 4c, varianta „lenient”: un fragment trimis conține o negație despre subiectul întrebării.

    Modelul lasă des "evidence" gol chiar și când răspunsul „Nu, …” este corect, iar uneori
    negația se află în titlul secțiunii („Ce nu acoperă garanția”), nu în propoziția copiată.
    Ca alternativă la `negation_supported`, se verifică direct fragmentele.

    Pași:
        1. Extrage subiectul întrebării: rădăcinile cuvintelor din întrebare, fără numele de
           produse și documente (`entity_stems`, din titluri) și fără cuvinte interogative.
        2. Răspunsul este acceptat dacă un fragment selectat conține o negație/restricție ȘI
           cel puțin o rădăcină din subiect. Exemplu: la „Cât cântărește televizorul?” subiectul
           este {„canta”}; niciun fragment nu vorbește despre greutate, deci un „Nu, …” este respins.

    Argumente:
        question:     întrebarea clientului.
        chunks:       fragmentele trimise LLM-ului.
        entity_stems: rădăcinile cuvintelor din titlurile documentelor.

    Returnează:
        True dacă există un fragment care neagă ceva despre subiectul întrebării.
    """
    topic = set(ro_tokenizer(question)) - entity_stems - _QUESTION_WORDS
    if not topic:
        return False
    for c in chunks:
        if re.search(_NEGATION, normalize_ro(c["text"])) and topic & set(ro_tokenizer(c["text"])):
            return True
    return False


def _norm_num(text: str) -> str:
    """Elimină separatorul de mii din numere („6.499” / „6 499” -> „6499”), ca să fie comparabile."""
    return re.sub(r"(?<=\d)[.\s](?=\d{3}(?!\d))", "", text)


def numbers_grounded(answer: str, chunks: list[dict]) -> bool:
    """Stratul 4b: verifică dacă orice număr din răspuns (preț, termen, procent) apare în fragmente.

    Prinde valorile inventate, de exemplu „2500 mAh” când documentul nu menționează
    capacitatea bateriei. Este o verificare deterministă de fidelitate (faithfulness),
    care nu depinde de un alt LLM.

    Pași:
        1. Extrage toate numerele din fragmente (normalizate: fără separator de mii, „,” -> „.”).
        2. Extrage toate numerele din răspuns, cu aceeași normalizare.
        3. Răspunsul trece doar dacă fiecare număr din el se regăsește în fragmente.

    Argumente:
        answer: răspunsul generat.
        chunks: fragmentele trimise LLM-ului.

    Returnează:
        True dacă toate numerele sunt susținute (sau dacă răspunsul nu conține numere).
    """
    # ---- Pasul 1: numerele din context ----
    context = _norm_num(" ".join(c["text"] for c in chunks))
    ctx_nums = {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", context)}

    # ---- Pasul 2: numerele din răspuns ----
    ans_nums = [n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", _norm_num(answer))]

    # ---- Pasul 3: fiecare număr din răspuns trebuie să existe în context ----
    return all(n in ctx_nums for n in ans_nums)
