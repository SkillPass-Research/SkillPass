"""The one text normaliser.

CER scores a transcription against the skill's transcription target (§4.1,
D17), and both sides pass through `normalise` so that the score measures
characters recovered, not how a reader chose to lay them out.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RUN = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Return `text` in NFC with every whitespace run collapsed to one space and the ends stripped.

    No case folding. Line breaks, indentation and tabs all become single
    spaces, so a score built on this ignores layout entirely. Zero-width and
    other non-whitespace format characters are not whitespace and survive.
    """
    return _WHITESPACE_RUN.sub(" ", unicodedata.normalize("NFC", text)).strip()
