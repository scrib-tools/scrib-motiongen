# SPDX-License-Identifier: GPL-3.0-or-later
"""The text encoder's weights in mapped files instead of commit (2026-12-07).

On Windows safetensors + torch map a weights file copy-on-write, and Windows reserves commit (RAM + page file) for all of it:
15 GB for the 8B encoder before a byte is read. With other programs holding the commit, the load died with an access violation
and no message. Here the files are mapped read-only, and the weights LLM2Vec changes (it merges a LoRA adapter into them) move
to a scratch file first. Neither needs commit: their pages are cache the system may write out and read again.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}


class ReadOnlyWeights:
    """The part of `safetensors.safe_open` that transformers' loader uses, over a read-only map."""

    def __init__(self, path, framework: str = "pt", device: str = "cpu"):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
        self._meta, self._table, self._start = head.pop("__metadata__", {}), head, 8 + n
        self._map = np.memmap(path, dtype=np.uint8, mode="r")

    def keys(self):
        return list(self._table)

    def metadata(self):
        return self._meta

    def get_tensor(self, name: str) -> torch.Tensor:
        t = self._table[name]
        a, b = t["data_offsets"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "the buffer is not writable": on purpose
            return torch.frombuffer(self._map[self._start + a : self._start + b], dtype=DTYPES[t["dtype"]]).reshape(t["shape"])

    get_slice = get_tensor  # the loader takes `[...]` of it: a view

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None  # the tensors keep the map


def scratch_copy(t: torch.Tensor, folder: Path) -> torch.Tensor:
    """`t` in a new file of `folder`, writable."""
    fd, path = tempfile.mkstemp(suffix=".w", dir=folder)
    os.close(fd)
    out = torch.frombuffer(np.memmap(path, dtype=np.uint8, mode="w+", shape=(t.nbytes,)), dtype=t.dtype).reshape(t.shape)
    return out.copy_(t)


@contextlib.contextmanager
def mapped_weights(folder: Path):
    """Inside, transformers maps safetensors files read-only, and peft merges LoRA weights into copies in `folder` (~14 GB;
    the caller deletes it once the model is gone)."""
    import transformers.modeling_utils as mu
    from peft.tuners.lora.layer import Linear

    old_open, old_merge = mu.safe_open, Linear.merge

    def merge(self, *a, **kw):
        w = self.get_base_layer().weight
        w.data = scratch_copy(w.data, folder)
        return old_merge(self, *a, **kw)

    mu.safe_open, Linear.merge = ReadOnlyWeights, merge
    try:
        yield
    finally:
        mu.safe_open, Linear.merge = old_open, old_merge
