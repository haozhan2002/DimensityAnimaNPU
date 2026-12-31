"""Zero-dependency pure-Python + NumPy reader for `.safetensors` (including BF16/FP16/FP32).

Avoids heavy PyTorch startup overhead and lets any standard Python 3 + NumPy
environment stream weights directly from `anima-turbo-v1.1.safetensors`,
`qwen_3_06b_base.safetensors`, and `qwen_image_vae.safetensors`.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


class SafeTensorsReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fp = self.path.open("rb")
        header_len = struct.unpack("<Q", self._fp.read(8))[0]
        header_bytes = self._fp.read(header_len)
        self._data_offset = 8 + header_len
        raw_header = json.loads(header_bytes.decode("utf-8"))
        self.metadata: Dict = raw_header.pop("__metadata__", {})
        self.tensors: Dict[str, Dict] = raw_header

    def keys(self) -> List[str]:
        return list(self.tensors.keys())

    def shape(self, key: str) -> List[int]:
        return list(self.tensors[key]["shape"])

    def dtype(self, key: str) -> str:
        return self.tensors[key]["dtype"]

    def get_float32(self, key: str) -> np.ndarray:
        info = self.tensors[key]
        dtype_str = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        self._fp.seek(self._data_offset + start)
        raw = self._fp.read(end - start)

        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return np.ascontiguousarray(f32.reshape(shape))
        if dtype_str == "F16":
            return np.ascontiguousarray(np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape))
        if dtype_str == "F32":
            return np.ascontiguousarray(np.frombuffer(raw, dtype="<f4").reshape(shape).copy())
        if dtype_str == "I32":
            return np.ascontiguousarray(np.frombuffer(raw, dtype="<i4").astype(np.float32).reshape(shape))
        raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for key '{key}'")

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> "SafeTensorsReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()
