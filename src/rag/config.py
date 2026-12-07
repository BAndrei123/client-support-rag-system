"""Modulul de configurare al asistentului RAG.

Rol:
    Citește fișierul `config.yaml` (modele, parametri de retrieval, praguri de abținere,
    profiluri experimentale) și îl transformă într-un dicționar Python folosit de toate
    celelalte componente.

    Dacă scriptul `scripts/calibrate.py` a fost rulat, pragurile calibrate din
    `data/index/thresholds.json` suprascriu automat pragurile implicite din `config.yaml`.
"""
import json
from pathlib import Path

import yaml

# Rădăcina proiectului (folderul care conține config.yaml); src/rag/config.py -> urcăm 2 niveluri
ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Încarcă și pregătește configurația proiectului.

    Pași:
        1. Citește fișierul YAML (implicit `config.yaml` din rădăcina proiectului).
        2. Transformă toate căile relative din secțiunea `paths` în căi absolute,
           astfel încât scripturile să funcționeze indiferent de folderul curent.
        3. Dacă există fișierul cu praguri calibrate, îl citește și suprascrie
           valorile din secțiunea `thresholds`.

    Argumente:
        path: calea către un fișier de configurare alternativ; dacă lipsește,
              se folosește `config.yaml` din rădăcina proiectului.

    Returnează:
        Dicționarul de configurare, gata de folosit.
    """
    # ---- Pasul 1: citirea fișierului YAML ----
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # ---- Pasul 2: căile devin absolute, relativ la rădăcina proiectului ----
    cfg["paths"] = {k: str(ROOT / v) for k, v in cfg["paths"].items()}

    # ---- Pasul 3: pragurile calibrate (dacă există) suprascriu valorile implicite ----
    th_path = Path(cfg["paths"]["thresholds"])
    if th_path.exists():
        with open(th_path, "r", encoding="utf-8") as f:
            cfg["thresholds"].update(json.load(f))

    return cfg
