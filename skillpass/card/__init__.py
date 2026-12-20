"""The embedding card (ARCHITECTURE.md §5.1, D26 to D29).

A card is the skill's token embeddings moved so that the authorized model's
residual stream after block `k` is unchanged under generic probe suffixes,
while every vector is nearer, in the model's embedding table, to a token of
a decoy document than to its own. The model reads the skill; a nearest-token
decode reads the decoy. Nothing is trained.

`embed` turns a skill into ids and embeddings and finds each token's
nearest-neighbour margin; `decoy` builds the decoy's ids under one of three
policies; `objective` holds the hinge term and the probe set; `optimise`
runs Adam; `file` writes and reads a card and its sidecar. `torch` is
imported only where a model is touched, so `file` and the decoy's alignment
stay importable without the gpu group.
"""

from skillpass.card.file import (
    CARD_FILE,
    PLAIN_FILE,
    SIDECAR_FILE,
    Card,
    read_card,
    read_plain,
    write_card,
    write_plain,
)

__all__ = [
    "CARD_FILE",
    "PLAIN_FILE",
    "SIDECAR_FILE",
    "Card",
    "read_card",
    "read_plain",
    "write_card",
    "write_plain",
]
