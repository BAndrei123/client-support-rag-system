"""Construiește indexul bazei de cunoștințe (se rulează o dată, înainte de orice altceva).

Rol:
    Pregătește toate datele de care are nevoie asistentul la rulare:
        1. încarcă documentele din `data/kb/`;
        2. le împarte în fragmente (câte o secțiune `## `);
        3. generează contextul fiecărui fragment cu LLM-ul local (contextual chunking din 007);
        4. calculează embedding-urile fragmentelor (simple și cu context);
        5. salvează totul în `data/index/`.

    Contextul generat este păstrat într-un cache (`context_cache.json`), deci la o rulare
    ulterioară se regenerează doar pentru fragmentele noi sau modificate.

Utilizare:
    python scripts/build_index.py              # complet
    python scripts/build_index.py --no-context # fără contextual chunking (mai rapid)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

# Permite importul pachetului `rag` din folderul src/ și afișarea diacriticelor în consola Windows
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rag.chunking import add_context, chunk_documents, indexed_text, load_kb  # noqa: E402
from rag.config import load_config  # noqa: E402
from rag.embeddings import Embedder  # noqa: E402
from rag.llm import LocalLLM  # noqa: E402


def main():
    """Punctul de intrare al scriptului: execută toți pașii de construire a indexului."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-context", action="store_true", help="sare peste contextual chunking")
    args = ap.parse_args()

    cfg = load_config()
    idx_dir = Path(cfg["paths"]["index_dir"])
    idx_dir.mkdir(parents=True, exist_ok=True)

    # ---- Pasul 1 + 2: încărcarea documentelor și împărțirea în fragmente ----
    docs = load_kb(cfg["paths"]["kb_dir"])
    chunks = chunk_documents(docs)
    print(f"{len(docs)} documente -> {len(chunks)} fragmente")

    # ---- Pasul 3: contextual chunking, cu cache ----
    # Cheia din cache = hash(versiune prompt + model + text fragment + text document), astfel
    # încât orice modificare a documentului, a modelului sau a promptului regenerează contextul.
    cache_path = idx_dir / "context_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    doc_text = {d["doc_id"]: d["text"] for d in docs}

    if not args.no_context:
        llm = LocalLLM(cfg["models"]["llm"], cfg["models"]["ollama_host"])
        t0 = time.time()
        for i, c in enumerate(chunks, 1):
            key = hashlib.sha1(
                ("v3" + cfg["models"]["llm"] + c["text"] + doc_text[c["doc_id"]]).encode("utf-8")
            ).hexdigest()
            # Contextul se generează doar dacă nu există deja în cache
            if key not in cache:
                cache[key] = add_context(llm, c["text"], doc_text[c["doc_id"]], c["title"])
                print(f"  [{i}/{len(chunks)}] {c['id']}: {cache[key][:90]}")
            c["context"] = cache[key]
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Context generat în {time.time() - t0:.1f}s")

    # ---- Pasul 4: embedding-urile (simple pentru baseline, cu context pentru proposed) ----
    embedder = Embedder(cfg["models"]["embedding"])
    emb_plain = embedder.embed_passages([indexed_text(c, False) for c in chunks])
    emb_ctx = embedder.embed_passages([indexed_text(c, True) for c in chunks])

    # ---- Pasul 5: salvarea indexului ----
    np.save(idx_dir / "emb_plain.npy", emb_plain)
    np.save(idx_dir / "emb_ctx.npy", emb_ctx)
    (idx_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Index salvat în {idx_dir} (dim={emb_plain.shape[1]})")


if __name__ == "__main__":
    main()
