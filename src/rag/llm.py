"""Clientul pentru modelul de limbaj (LLM) local, rulat prin Ollama.

Rol:
    Oferă o interfață simplă (`chat`, `ask`, `ask_json`) peste serverul Ollama local.
    Înlocuiește clientul Anthropic (Claude) din notebook-ul `007_contextual.ipynb`,
    astfel încât întregul sistem să ruleze local, fără API-uri plătite.

    LLM-ul este folosit în trei locuri:
        - generarea contextului pentru fragmente (contextual chunking, `chunking.py`);
        - generarea răspunsului final cu citări (`generator.py`);
        - evaluarea automată a răspunsurilor, ca „LLM-as-judge” (`evaluation.py`).
"""
import json
import re

import ollama


class LocalLLM:
    """Învelitoare (wrapper) peste un model servit de Ollama.

    Rol:
        Ascunde detaliile bibliotecii `ollama` și impune setări reproductibile:
        temperatură 0 (implicit) și seed fix, ca rulările repetate să dea același rezultat.

    Atribute:
        model:   numele modelului Ollama (ex. "qwen2.5:3b").
        _client: clientul Ollama conectat la serverul local.
    """

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        """Creează clientul.

        Argumente:
            model: numele modelului din Ollama (trebuie descărcat cu `ollama pull <model>`).
            host:  adresa serverului Ollama (implicit cel local, portul 11434).
        """
        self.model = model
        self._client = ollama.Client(host=host)

    def chat(
        self,
        messages: list[dict],
        system: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int = 600,
    ) -> str:
        """Trimite o conversație modelului și returnează textul răspunsului.

        Pași:
            1. Adaugă promptul de sistem (dacă există) la începutul conversației.
            2. Apelează modelul cu opțiunile de generare (temperatură, limită de tokeni, seed).
            3. Extrage și returnează textul generat.

        Argumente:
            messages:    lista de mesaje, fiecare de forma {"role": "user"/"assistant", "content": "..."}.
            system:      promptul de sistem (instrucțiunile generale ale modelului).
            temperature: 0 = răspuns determinist; valori mai mari = răspunsuri mai variate.
            json_mode:   dacă True, Ollama forțează ieșirea să fie un obiect JSON valid.
            max_tokens:  numărul maxim de tokeni generați.

        Returnează:
            Textul brut generat de model.
        """
        # ---- Pasul 1: construirea listei de mesaje (sistem + conversație) ----
        msgs = ([{"role": "system", "content": system}] if system else []) + messages

        # ---- Pasul 2: apelul către modelul local ----
        resp = self._client.chat(
            model=self.model,
            messages=msgs,
            format="json" if json_mode else None,
            options={"temperature": temperature, "num_predict": max_tokens, "seed": 42},
        )

        # ---- Pasul 3: extragerea textului ----
        return resp["message"]["content"]

    def ask(self, prompt: str, **kw) -> str:
        """Scurtătură pentru o singură întrebare (un singur mesaj de tip "user").

        Argumente:
            prompt: textul trimis modelului.
            **kw:   orice opțiune acceptată de `chat` (system, temperature, max_tokens...).

        Returnează:
            Textul generat de model.
        """
        return self.chat([{"role": "user", "content": prompt}], **kw)

    def ask_json(self, prompt: str, system: str | None = None, **kw) -> dict:
        """Trimite o întrebare și interpretează răspunsul ca obiect JSON.

        Este folosită oriunde avem nevoie de un răspuns structurat
        (ex. {"answerable": ..., "answer": ..., "citations": [...]}).

        Argumente:
            prompt: textul trimis modelului.
            system: promptul de sistem.
            **kw:   alte opțiuni pentru `chat`.

        Returnează:
            Dicționarul obținut din JSON-ul generat sau {} dacă textul nu poate fi interpretat.
            Tot {} se întoarce dacă Ollama oprește generarea cu eroare (ex. „token repeat limit
            reached”, când modelul intră într-o buclă de repetiții): rezultatul e tratat ca un
            JSON invalid, nu oprește tot programul.
        """
        import ollama

        try:
            raw = self.chat([{"role": "user", "content": prompt}], system=system, json_mode=True, **kw)
        except ollama.ResponseError:
            return {}
        return parse_json(raw)


def parse_json(raw: str) -> dict:
    """Interpretează robust un obiect JSON din textul generat de model.

    Modelele mici pot adăuga text înainte sau după JSON. De aceea:
        1. se încearcă interpretarea directă a întregului text;
        2. dacă eșuează, se caută primul bloc `{ ... }` din text și se încearcă din nou;
        3. dacă și asta eșuează, se returnează un dicționar gol (tratat ca „nu știu” mai departe).

    Argumente:
        raw: textul brut generat de model.

    Returnează:
        Dicționarul interpretat sau {}.
    """
    # ---- Pasul 1: încercare directă ----
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # ---- Pasul 2: căutarea unui bloc JSON în interiorul textului ----
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    # ---- Pasul 3: nimic valid -> dicționar gol ----
    return {}
