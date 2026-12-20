"""The readers: one `read(prompt)` and `read_embeds(card, prompt, skill_text)` interface over
every model being measured.

Importing this package imports no wrapper; `make_reader` imports the one
an entry needs, and nothing heavy is imported until a model is loaded.
"""

from skillpass.models.base import Reader, ReaderError, make_reader

__all__ = ["Reader", "ReaderError", "make_reader"]
