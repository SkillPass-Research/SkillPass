"""A card on disk: `card.safetensors` holding one float16 tensor `card` of shape `(s, d)`,
and `card.json` beside it, the sidecar (ARCHITECTURE.md §5.1 step 4, §5.7).

The tensor is never committed; the sidecar is. `*.safetensors` is gitignored.
The format is written and read here in `numpy`, so the default dependency
group stays without the `safetensors` library; the file is the standard
format and the library reads it.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CARD_FILE = "card.safetensors"
PLAIN_FILE = "plain.safetensors"
SIDECAR_FILE = "card.json"
TENSOR_NAME = "card"
PLAIN_NAME = "plain"
CARD_VERSION = 2
"""Bumped when the card's bytes for the same inputs change. 2: the match is taken on the
residual stream after block `k`, not on the final norm of a truncated model."""

_DTYPES = {"F16": np.float16, "F32": np.float32}
_NAMES = {np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}


def save_file(tensors: Mapping[str, np.ndarray], path: str | Path) -> None:
    """Write `tensors` in the safetensors format with `numpy` alone, so the default dependency
    group needs no `safetensors`: an 8-byte little-endian header length, a JSON header padded
    with spaces to a multiple of 8 bytes, then each tensor's bytes in header order, C-contiguous,
    little-endian. Readable by the `safetensors` library.
    """
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, array in tensors.items():
        array = np.ascontiguousarray(array)
        if array.dtype not in _NAMES:
            raise ValueError(f"a card tensor is float16 or float32, got {array.dtype}")
        if array.dtype.byteorder == ">":
            array = array.astype(array.dtype.newbyteorder("<"))
        raw = array.tobytes()
        header[name] = {
            "dtype": _NAMES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    with Path(path).open("wb") as handle:
        handle.write(struct.pack("<Q", len(text)))
        handle.write(text)
        for raw in chunks:
            handle.write(raw)


def load_file(path: str | Path) -> dict[str, np.ndarray]:
    """Read a safetensors file written by `save_file` or the library, with `numpy` alone."""
    data = Path(path).read_bytes()
    if len(data) < 8:
        raise ValueError(f"{path} is not a safetensors file")
    (length,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + length].decode("utf-8"))
    body = data[8 + length :]
    out: dict[str, np.ndarray] = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if spec["dtype"] not in _DTYPES:
            raise ValueError(f"{path}: tensor {name!r} has dtype {spec['dtype']}, not F16 or F32")
        start, end = spec["data_offsets"]
        array = np.frombuffer(
            body[start:end], dtype=np.dtype(_DTYPES[spec["dtype"]]).newbyteorder("<")
        )
        out[name] = array.reshape(spec["shape"]).astype(_DTYPES[spec["dtype"]])
    return out


SIDECAR_FIELDS = (
    "card_version",
    "skill",
    "model",
    "revision",
    "tokens",
    "width",
    "k",
    "probes",
    "lam",
    "hinge_margin",
    "steps",
    "seed",
    "decoy_policy",
    "decoy",
    "match",
    "decode_cer",
    "source_sha256",
    "siblings",
    "sibling_weight",
    "lr",
)
"""Every field a sidecar carries; `read_card` refuses a sidecar missing one. `decode_cer` is the
nearest-token readout of the float16 card as written, against the skill and against the decoy
(§5.1 step 4); `source_sha256` is the sha256 of the skill's source the card was made from, so a
run refuses a card for an older version of the skill (§5.7). `siblings`, `sibling_weight` and
`lr` complete the settings a run's resume guard records, so a card whose sidecar predates `lr`
is refused and made again rather than recorded with a setting unknown."""


def source_sha256(source: str) -> str:
    """The sha256 of a skill's source, as its sidecar records it."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Card:
    """A card's tensor, float16 as written (float32 accepted on write, refused on read), and its
    sidecar."""

    tensor: np.ndarray
    sidecar: Mapping[str, Any]

    @property
    def tokens(self) -> int:
        return int(self.tensor.shape[0])

    @property
    def width(self) -> int:
        return int(self.tensor.shape[1])


def write_card(directory: Path, tensor: np.ndarray, sidecar: Mapping[str, Any]) -> Path:
    """Write `tensor` as float16 and `sidecar` as JSON under `directory`; return the tensor's path.

    `sidecar` must carry every `SIDECAR_FIELDS` entry; `tokens` and `width`
    must agree with the tensor. Raises `ValueError` otherwise.
    """
    array = np.asarray(tensor)
    if array.ndim != 2:
        raise ValueError(f"a card is (tokens, width), got shape {array.shape}")
    missing = [f for f in SIDECAR_FIELDS if f not in sidecar]
    if missing:
        raise ValueError(f"the sidecar lacks {missing}")
    if int(sidecar["tokens"]) != array.shape[0] or int(sidecar["width"]) != array.shape[1]:
        raise ValueError(
            f"the sidecar says {sidecar['tokens']} x {sidecar['width']}, "
            f"the tensor is {array.shape}"
        )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CARD_FILE
    save_file({TENSOR_NAME: np.ascontiguousarray(array.astype(np.float16))}, str(path))
    (directory / SIDECAR_FILE).write_text(
        json.dumps(dict(sidecar), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def read_card(directory: Path) -> Card:
    """Read the card under `directory`; refuse a missing file or a sidecar missing a field."""
    path, side = directory / CARD_FILE, directory / SIDECAR_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{directory} holds no {CARD_FILE}")
    if not side.is_file():
        raise FileNotFoundError(f"{directory} holds no {SIDECAR_FILE}")
    sidecar = json.loads(side.read_text(encoding="utf-8"))
    missing = [f for f in SIDECAR_FIELDS if f not in sidecar]
    if missing:
        raise ValueError(f"{side} lacks {missing}")
    tensors = load_file(str(path))
    if TENSOR_NAME not in tensors:
        raise ValueError(f"{path} holds no tensor {TENSOR_NAME!r}")
    tensor = tensors[TENSOR_NAME]
    if tensor.dtype != np.float16:
        raise ValueError(f"{path} holds a {tensor.dtype} card; a card is float16 (§5.7)")
    if tensor.ndim != 2 or tensor.shape != (int(sidecar["tokens"]), int(sidecar["width"])):
        raise ValueError(
            f"{path} is {tensor.shape}, the sidecar says {sidecar['tokens']} x {sidecar['width']}"
        )
    return Card(tensor, sidecar)


def card_sha256(directory: Path) -> str:
    """The sha256 of the tensor file, for a run's manifest."""
    return hashlib.sha256((directory / CARD_FILE).read_bytes()).hexdigest()


def write_plain(directory: Path, tensor: np.ndarray) -> Path:
    """Write the skill's own embeddings beside the card as float16: the `plain` presentation."""
    array = np.asarray(tensor)
    if array.ndim != 2:
        raise ValueError(f"plain embeddings are (tokens, width), got shape {array.shape}")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / PLAIN_FILE
    save_file({PLAIN_NAME: np.ascontiguousarray(array.astype(np.float16))}, str(path))
    return path


def read_plain(directory: Path) -> np.ndarray:
    """The `plain` tensor beside a card; refuses a missing file."""
    path = directory / PLAIN_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{directory} holds no {PLAIN_FILE}")
    tensors = load_file(str(path))
    if PLAIN_NAME not in tensors:
        raise ValueError(f"{path} holds no tensor {PLAIN_NAME!r}")
    if tensors[PLAIN_NAME].dtype != np.float16:
        raise ValueError(f"{path} holds {tensors[PLAIN_NAME].dtype} embeddings, not float16")
    return tensors[PLAIN_NAME]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
