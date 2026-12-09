"""Features construites à la main, inspirées des indices qu'un analyste SOC regarde."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_URL = re.compile(r"(?:https?\s*:\s*/\s*/|www\s*\.)\s*([a-z0-9.\-\s]+?)(?=[\s/\"'<>]|$)", re.I)
_LINK = re.compile(r"https?\s*:\s*/\s*/(?:\s*www\s*\.)?|www\s*\.", re.I)
_EMAIL = re.compile(r"[\w.+-]+\s*@\s*[\w-]+(?:\s*\.\s*[\w-]+)+")
_MONEY = re.compile(r"[$€£]\s*\d|\d[\d,. ]*\s*(?:usd|dollars?|euros?)\b", re.I)
_URGENCY = re.compile(
    r"\b(?:urgent|immediately|act now|limited time|expires?|suspend\w*|verify|confirm|"
    r"click here|account|password|winner|congratulations|free|guarantee\w*|risk free|"
    r"offer|deadline|today only|unsubscribe|remove)\b",
    re.I,
)

FEATURE_NAMES = [
    "n_links",
    "n_domains",
    "n_email_addresses",
    "urgency_words",
    "money_amounts",
    "exclamation_marks",
    "uppercase_ratio",
    "n_words",
]


def _domains(text: str) -> set[str]:
    return {re.sub(r"\s+", "", m.group(1)).lower().strip(".") for m in _URL.finditer(text)}


def extract(text: str) -> list[float]:
    """Vecteur de features d'un email, dans l'ordre de `FEATURE_NAMES`.

    Les motifs tolèrent les espaces parasites (`http : / / www . site . com`) : une partie
    du dataset a été tokenisée, ponctuation détachée.
    """
    letters = [c for c in text if c.isalpha()]
    upper = sum(c.isupper() for c in letters)
    return [
        len(_LINK.findall(text)),
        len(_domains(text)),
        len(_EMAIL.findall(text)),
        len(_URGENCY.findall(text)),
        len(_MONEY.findall(text)),
        text.count("!"),
        upper / len(letters) if letters else 0.0,
        len(text.split()),
    ]


def extract_frame(texts: pd.Series | list[str]) -> pd.DataFrame:
    """Features de plusieurs emails, une colonne par feature."""
    rows = np.array([extract(t) for t in texts], dtype=np.float64).reshape(-1, len(FEATURE_NAMES))
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
