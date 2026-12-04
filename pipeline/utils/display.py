"""
utils/display.py - make Arabic text readable in matplotlib.

matplotlib draws characters left to right and does not join Arabic letters, so a
raw Arabic label shows up reversed and as isolated letters. arabic_reshaper joins
the letters into their contextual forms and python-bidi puts them in visual
(right-to-left) order.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def ar_label(text: object) -> str:
    """Return a label that matplotlib renders correctly for Arabic (unchanged for Latin text)."""
    s = "" if text is None else str(text)
    if not any("؀" <= ch <= "ۿ" for ch in s):
        return s
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
    except ImportError:
        log.warning("arabic_reshaper / python-bidi not installed: Arabic labels will render reversed. "
                    "pip install arabic-reshaper python-bidi")
        return s
    return get_display(arabic_reshaper.reshape(s))
