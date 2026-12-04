"""
utils/normalize.py - the ONE place where Arabic text is normalised in this project.

Every script that changes Arabic characters must call a function from this file;
nothing else may re-implement these rules (project rule, see the
arabic-text-preprocessing skill).

Two entry points, because the project needs two different things:

normalize_arabic(text)
    Light normalisation that follows the project defaults:
        unify alef forms (أ إ آ -> ا) ............ ON
        remove tatweel (ـ) ....................... ON
        remove diacritics ........................ OFF by default (flag REMOVE_DIACRITICS,
                                                   env var EGX_REMOVE_DIACRITICS=1 turns it on)
        taa marbuta (ة -> ه) ..................... OFF
    Used for text that is shown to people or (optionally, flag
    NORMALIZE_MODEL_INPUT) sent to the models.

matching_key(text)
    Aggressive key used ONLY for de-duplication and keyword/topic matching in
    01_prepare_events.py. It deliberately goes further than the defaults
    (diacritics removed, ة -> ه, ى -> ي, wasla ٱ -> ا, Arabic-Indic digits -> 0-9,
    punctuation removed, lower-case), because two copies of the same headline
    that differ only in spelling must collapse to one key, and the topic
    regexes in 01 are written in this spelling (e.g. "الماليه").
    Changing this function changes which rows are dropped as duplicates and
    which topic an article gets, i.e. it changes results.
"""
from __future__ import annotations

import os
import re

# Arabic diacritics (harakat, tanween, shadda, sukun, dagger alef) and Quranic marks.
# U+064B..U+065F harakat/tanween/shadda/sukun, U+0670 dagger alef, U+06D6..U+06ED Quranic marks.
# (U+0660..U+0669 are Arabic-Indic DIGITS and must not be in this range.)
_DIACRITICS_RX = re.compile("[ً-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ALEF_RX = re.compile("[أإآ]")          # أ إ آ
_WASLA = "ٱ"                                       # ٱ (only in matching keys)
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_PUNCT_RX = re.compile(r"[\"'“”«»‘’\-–—:،,.؛;!؟?()\[\]]")
_SPACE_RX = re.compile(r"\s+")


def _env_flag(name: str, default: bool) -> bool:
    """Read a boolean flag from the environment (the notebook passes its config this way)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Default for diacritics comes from the notebook config cell (REMOVE_DIACRITICS).
REMOVE_DIACRITICS: bool = _env_flag("EGX_REMOVE_DIACRITICS", False)


def normalize_arabic(
    text: object,
    *,
    unify_alef: bool = True,
    remove_tatweel: bool = True,
    remove_diacritics: bool | None = None,
    taa_marbuta_to_ha: bool = False,
) -> str:
    """Project-default Arabic normalisation. Non-strings become ""."""
    if not isinstance(text, str):
        return ""
    if remove_diacritics is None:
        remove_diacritics = REMOVE_DIACRITICS
    s = text
    if remove_diacritics:
        s = _DIACRITICS_RX.sub("", s)
    if remove_tatweel:
        s = s.replace(_TATWEEL, "")
    if unify_alef:
        s = _ALEF_RX.sub("ا", s)
    if taa_marbuta_to_ha:
        s = s.replace("ة", "ه")
    return s


def matching_key(text: object, digits: bool = True) -> str:
    """Key for de-duplication and keyword matching (see module docstring for why it is aggressive).

    Output is identical to the original common.norm_ar, so events.csv does not change.
    """
    if not isinstance(text, str):
        return ""
    # diacritics are always removed here: a key must not depend on optional harakat
    s = normalize_arabic(text, remove_diacritics=True, taa_marbuta_to_ha=False)
    s = s.replace(_WASLA, "ا")
    s = s.replace("ى", "ي").replace("ة", "ه")   # ى -> ي, ة -> ه
    if digits:
        s = s.translate(_AR_DIGITS)
    s = _PUNCT_RX.sub(" ", s)
    return _SPACE_RX.sub(" ", s).strip().lower()
