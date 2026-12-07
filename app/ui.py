"""Interfața de chat a asistentului (Streamlit).

Rol:
    Interfața cerută de tema P05: utilizatorul pune întrebări în limbaj natural și vede:
        - răspunsul asistentului sau mesajul de abținere (cu fundal roșu și motivul);
        - sursele folosite (documentul, secțiunea, textul fragmentului, scorurile);
        - timpul petrecut în fiecare etapă.
    Din bara laterală se poate schimba configurația (baseline / proposed / ablații) pentru
    a compara comportamentul în timpul demo-ului.

Pornire:
    streamlit run app/ui.py
"""
import sys
from pathlib import Path

import streamlit as st

# Permite importul pachetului `rag` din folderul src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.config import load_config  # noqa: E402
from rag.pipeline import RAGPipeline, Resources  # noqa: E402

st.set_page_config(page_title="Asistent suport TechNova", page_icon="💬", layout="centered")


@st.cache_resource(show_spinner="Se încarcă modelele…")
def get_resources():
    """Încarcă modelele o singură dată per proces Streamlit.

    Fără cache, Streamlit ar reîncărca modelele la fiecare interacțiune (re-rulează scriptul).
    """
    return Resources(load_config())


res = get_resources()

# =====================================================================================
#  Bara laterală: alegerea configurației și opțiuni de afișare
# =====================================================================================
with st.sidebar:
    st.header("Setări")
    profile = st.selectbox(
        "Configurație",
        list(res.cfg["profiles"]),
        index=list(res.cfg["profiles"]).index("proposed"),
        help="baseline = doar căutare vectorială, fără porți de abținere; "
        "proposed = BM25 + vector + RRF + reranking + abținere în 4 straturi",
    )
    st.caption(f"LLM: `{res.cfg['models']['llm']}`")
    st.caption(f"Praguri: {res.cfg['thresholds']}")
    show_scores = st.checkbox("Arată scorurile de retrieval", value=True)
    if st.button("Conversație nouă"):
        st.session_state.messages = []


@st.cache_resource
def get_pipeline(profile: str):
    """Creează (o singură dată) pipeline-ul pentru profilul ales, refolosind modelele încărcate."""
    return RAGPipeline(res, profile)


pipe = get_pipeline(profile)

st.title("💬 Asistent suport clienți TechNova")
st.caption("Răspund doar pe baza documentelor magazinului (livrare, retur, garanție, produse, plăți…).")

# Istoricul conversației, păstrat între re-rulările scriptului
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_answer(out: dict):
    """Afișează un răspuns al asistentului.

    Pași:
        1. Răspunsul: text normal sau, la abținere, mesaj roșu + motivul abținerii.
        2. Sursele: fragmentele trimise LLM-ului; cele citate sunt marcate cu ✅.
           La abținere sunt afișate fragmentele analizate, pentru transparență.
        3. Timpii fiecărei etape.

    Argumente:
        out: dicționarul întors de `RAGPipeline.ask`.
    """
    # ---- Pasul 1: răspunsul sau abținerea ----
    if out["abstained"]:
        st.error(out["answer"], icon="🚫")
        st.caption(f"Motiv abținere: **{out['reason']}** – {out['reason_text']}")
    else:
        st.markdown(out["answer"])

    # ---- Pasul 2: sursele ----
    cited = set(out.get("citations", []))
    if out.get("context"):
        label = "📚 Surse" if not out["abstained"] else "🔎 Fragmente analizate (insuficiente)"
        with st.expander(f"{label} ({len(out['context'])})"):
            for c in out["context"]:
                mark = "✅ " if c["id"] in cited else ""
                st.markdown(f"**{mark}{c['title']} › {c['section']}**  `{c['id']}`")
                if show_scores:
                    st.caption(" · ".join(f"{k}: {v:.3f}" for k, v in c["scores"].items()))
                st.text(c["text"])

    # ---- Pasul 3: timpii pe etape ----
    t = out.get("timings", {})
    st.caption(" · ".join(f"{k}: {v:.2f}s" for k, v in t.items()))


# =====================================================================================
#  Conversația: reafișarea istoricului și tratarea unei întrebări noi
# =====================================================================================
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_answer(m["content"])

if question := st.chat_input("Întreabă despre livrare, retur, garanție, produse…"):
    # ---- Pasul 1: afișarea și memorarea întrebării ----
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # ---- Pasul 2: obținerea și afișarea răspunsului ----
    with st.chat_message("assistant"):
        with st.spinner("Caut în documente…"):
            out = pipe.ask(question)
        render_answer(out)

    # ---- Pasul 3: memorarea răspunsului în istoric ----
    st.session_state.messages.append({"role": "assistant", "content": out})
