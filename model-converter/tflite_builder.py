"""Spec-exact TFLite v3 (TFL3) FlatBuffer builder in pure Python + NumPy.

Supports full static-shape graphs for MediaTek Dimensity 9400+ (MT6991 / NPU 890)
and 9500 (MT6993 / NPU 990) LiteRT 2.5.0 execution, including:
  - FP32, FP16 (`DEQUANTIZE`), and INT8 (per-channel & per-tensor) constant weights
  - Exact Anima (Cosmos-Predict2 MiniTrainDIT), Qwen3-0.6B, LLMAdapter, and Wan 2.1 VAE ops
  - Verified against official `tensorflow/compiler/mlir/lite/schema/schema.fbs`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Minimal spec-exact FlatBuffer wire writer (little-endian, back-to-front)
# ---------------------------------------------------------------------------
class FlatBufferBuilder:
    def __init__(self, initial_size: int = 1024 * 64) -> None:
        self._buf = bytearray(initial_size)
        self._head = initial_size
        self._minalign = 1
        self._current_vtable: Optional[List[int]] = None
        self._object_start = 0

    def offset(self) -> int:
        return len(self._buf) - self._head

    def _grow(self, min_needed: int = 0) -> None:
        old_len = len(self._buf)
        new_len = max(old_len * 2, old_len + min_needed + 1024 * 1024)
        new_buf = bytearray(new_len)
        used = old_len - self._head
        new_buf[new_len - used :] = self._buf[self._head :]
        self._buf = new_buf
        self._head = new_len - used

    def prep(self, size: int, additional_bytes: int) -> None:
        if size > self._minalign:
            self._minalign = size
        align_size = (~(len(self._buf) - self._head + additional_bytes) + 1) & (size - 1)
        need = align_size + size + additional_bytes
        if self._head < need:
            self._grow(need)
            align_size = (~(len(self._buf) - self._head + additional_bytes) + 1) & (size - 1)
        self._head -= align_size
        self._buf[self._head : self._head + align_size] = b"\x00" * align_size

    def _place(self, fmt: str, val) -> None:
        sz = struct.calcsize(fmt)
        self._head -= sz
        struct.pack_into("<" + fmt, self._buf, self._head, val)

    def prepend_bool(self, val: bool) -> None:
        self.prep(1, 0)
        self._place("?", bool(val))

    def prepend_int8(self, val: int) -> None:
        self.prep(1, 0)
        self._place("b", int(val))

    def prepend_uint8(self, val: int) -> None:
        self.prep(1, 0)
        self._place("B", int(val))

    def prepend_uint16(self, val: int) -> None:
        self.prep(2, 0)
        self._place("H", int(val))

    def prepend_int32(self, val: int) -> None:
        self.prep(4, 0)
        self._place("i", int(val))

    def prepend_uint32(self, val: int) -> None:
        self.prep(4, 0)
        self._place("I", int(val))

    def prepend_int64(self, val: int) -> None:
        self.prep(8, 0)
        self._place("q", int(val))

    def prepend_float32(self, val: float) -> None:
        self.prep(4, 0)
        self._place("f", float(val))

    def prepend_uoffset_tr(self, off: int) -> None:
        self.prep(4, 0)
        rel = self.offset() - off + 4
        self._place("I", rel)

    def start_object(self, num_fields: int) -> None:
        self._current_vtable = [0] * num_fields
        self._object_start = self.offset()

    def _slot(self, slot: int) -> None:
        assert self._current_vtable is not None
        self._current_vtable[slot] = self.offset()

    def add_bool(self, slot: int, val: bool, default: bool = False) -> None:
        if bool(val) != default:
            self.prepend_bool(val)
            self._slot(slot)

    def add_int8(self, slot: int, val: int, default: int = 0) -> None:
        if int(val) != default:
            self.prepend_int8(val)
            self._slot(slot)

    def add_uint8(self, slot: int, val: int, default: int = 0) -> None:
        if int(val) != default:
            self.prepend_uint8(val)
            self._slot(slot)

    def add_int32(self, slot: int, val: int, default: int = 0) -> None:
        if int(val) != default:
            self.prepend_int32(val)
            self._slot(slot)

    def add_uint32(self, slot: int, val: int, default: int = 0) -> None:
        if int(val) != default:
            self.prepend_uint32(val)
            self._slot(slot)

    def add_float32(self, slot: int, val: float, default: float = 0.0) -> None:
        if float(val) != default:
            self.prepend_float32(val)
            self._slot(slot)

    def add_uoffset(self, slot: int, off: int) -> None:
        if off != 0:
            self.prepend_uoffset_tr(off)
            self._slot(slot)

    def end_object(self) -> int:
        assert self._current_vtable is not None
        self.prepend_int32(0)  # placeholder for soffset to vtable
        vtable_loc = self.offset()

        vt = self._current_vtable
        while vt and vt[-1] == 0:
            vt.pop()

        for field_off in reversed(vt):
            self.prepend_uint16((vtable_loc - field_off) if field_off != 0 else 0)

        object_size = vtable_loc - self._object_start
        self.prepend_uint16(object_size)
        vtable_size = (len(vt) + 2) * 2
        self.prepend_uint16(vtable_size)

        vtable_pos = self.offset()
        table_head = len(self._buf) - vtable_loc
        struct.pack_into("<i", self._buf, table_head, vtable_pos - vtable_loc)

        self._current_vtable = None
        return vtable_loc

    def create_str(self, s: str) -> int:
        raw = s.encode("utf-8")
        n = len(raw)
        self.prep(4, n + 1)
        self._head -= n + 1
        self._buf[self._head : self._head + n] = raw
        self._buf[self._head + n] = 0
        self.prepend_uint32(n)
        return self.offset()

    def create_byte_vector(self, data: bytes, force_align: int = 16) -> int:
        n = len(data)
        align = max(4, force_align)
        self.prep(align, n)
        self._head -= n
        self._buf[self._head : self._head + n] = data
        self.prepend_uint32(n)
        return self.offset()

    def create_int32_vector(self, vals: Sequence[int]) -> int:
        n = len(vals)
        self.prep(4, n * 4)
        for v in reversed(vals):
            self._place("i", int(v))
        self.prepend_uint32(n)
        return self.offset()

    def create_float32_vector(self, vals: np.ndarray | Sequence[float]) -> int:
        arr = np.ascontiguousarray(vals, dtype="<f4")
        raw = arr.tobytes()
        n = arr.size
        self.prep(4, len(raw))
        self._head -= len(raw)
        self._buf[self._head : self._head + len(raw)] = raw
        self.prepend_uint32(n)
        return self.offset()

    def create_int64_vector(self, vals: np.ndarray | Sequence[int]) -> int:
        arr = np.ascontiguousarray(vals, dtype="<i8")
        raw = arr.tobytes()
        n = arr.size
        self.prep(8, len(raw))
        self._head -= len(raw)
        self._buf[self._head : self._head + len(raw)] = raw
        self.prepend_uint32(n)
        return self.offset()

    def create_offset_vector(self, offs: Sequence[int]) -> int:
        n = len(offs)
        self.prep(4, n * 4)
        for off in reversed(offs):
            self.prepend_uoffset_tr(off)
        self.prepend_uint32(n)
        return self.offset()

    def finish(self, root_table: int, file_identifier: bytes = b"TFL3") -> bytes:
        assert len(file_identifier) == 4
        self.prep(self._minalign, 8)
        self._head -= 4
        self._buf[self._head : self._head + 4] = file_identifier
        self.prepend_uoffset_tr(root_table)
        return bytes(self._buf[self._head :])


# ---------------------------------------------------------------------------
# TFLite schema constants (exact values from schema.fbs)
# ---------------------------------------------------------------------------
class TensorType:
    FLOAT32 = 0
    FLOAT16 = 1
    INT32 = 2
    UINT8 = 3
    INT64 = 4
    INT8 = 9


class BuiltinOperator:
    ADD = 0
    CONCATENATION = 2
    CONV_2D = 3
    DEQUANTIZE = 6
    FULLY_CONNECTED = 9
    LOGISTIC = 14
    MUL = 18
    RESHAPE = 22
    SOFTMAX = 25
    GATHER = 36
    TRANSPOSE = 39
    MEAN = 40
    SUB = 41
    SPLIT = 49
    NEG = 59
    SLICE = 65
    RSQRT = 76
    RESIZE_NEAREST_NEIGHBOR = 97
    BATCH_MATMUL = 126
    GELU = 150


class BuiltinOptions:
    NONE = 0
    Conv2DOptions = 1
    FullyConnectedOptions = 8
    SoftmaxOptions = 9
    ConcatenationOptions = 10
    AddOptions = 11
    ReshapeOptions = 17
    MulOptions = 21
    GatherOptions = 23
    TransposeOptions = 26
    ReducerOptions = 27
    SubOptions = 28
    SplitOptions = 35
    DequantizeOptions = 38
    NegOptions = 42
    SliceOptions = 48
    ResizeNearestNeighborOptions = 74
    BatchMatMulOptions = 101
    GeluOptions = 116


class Padding:
    SAME = 0
    VALID = 1


class Activation:
    NONE = 0
    RELU = 1


@dataclass
class _QuantSpec:
    scales: np.ndarray  # float32 1D
    zero_points: np.ndarray  # int64 1D
    quantized_dimension: int = 0


@dataclass
class _TensorSpec:
    name: str
    shape: List[int]
    dtype: int
    buffer_idx: int
    quant: Optional[_QuantSpec] = None


@dataclass
class _OpSpec:
    opcode: int
    version: int
    inputs: List[int]
    outputs: List[int]
    options_type: int = BuiltinOptions.NONE
    options_params: Dict = field(default_factory=dict)


class TFLiteGraphBuilder:
    """High-level builder for static-shape TFLite v3 graphs (FP32 / FP16 / INT8 weights)."""

    def __init__(self, description: str = "DimensityAnima LiteRT Graph") -> None:
        self.description = description
        self._buffers: List[bytes] = [b""]  # Buffer 0 MUST be empty sentinel
        self._tensors: List[_TensorSpec] = []
        self._ops: List[_OpSpec] = []
        self._inputs: List[int] = []
        self._outputs: List[int] = []
        self._name_counter = 0

    def _auto_name(self, prefix: str) -> str:
        self._name_counter += 1
        return f"{prefix}_{self._name_counter}"

    def tensor_shape(self, tid: int) -> List[int]:
        return list(self._tensors[tid].shape)

    def add_input(self, name: str, shape: Sequence[int], dtype: int = TensorType.FLOAT32) -> int:
        tid = len(self._tensors)
        self._tensors.append(_TensorSpec(name=name, shape=list(shape), dtype=dtype, buffer_idx=0))
        self._inputs.append(tid)
        return tid

    def add_tensor(
        self,
        shape: Sequence[int],
        dtype: int = TensorType.FLOAT32,
        name: Optional[str] = None,
        quant: Optional[_QuantSpec] = None,
    ) -> int:
        tid = len(self._tensors)
        self._tensors.append(
            _TensorSpec(
                name=name or self._auto_name("t"),
                shape=list(shape),
                dtype=dtype,
                buffer_idx=0,
                quant=quant,
            )
        )
        return tid

    def add_const(
        self,
        arr: np.ndarray,
        name: Optional[str] = None,
        quant: Optional[_QuantSpec] = None,
    ) -> int:
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.float32:
            dtype = TensorType.FLOAT32
        elif arr.dtype == np.float16:
            dtype = TensorType.FLOAT16
        elif arr.dtype == np.int32:
            dtype = TensorType.INT32
        elif arr.dtype == np.int8:
            dtype = TensorType.INT8
        else:
            raise ValueError(f"Unsupported constant dtype: {arr.dtype}")

        buf_idx = len(self._buffers)
        self._buffers.append(arr.tobytes())
        tid = len(self._tensors)
        self._tensors.append(
            _TensorSpec(
                name=name or self._auto_name("c"),
                shape=list(arr.shape),
                dtype=dtype,
                buffer_idx=buf_idx,
                quant=quant,
            )
        )
        return tid

    def add_weight_const(
        self,
        weight_fp32: np.ndarray,
        weight_mode: str = "fp32",
        quant_dim: int = 0,
        name: Optional[str] = None,
    ) -> int:
        """Store a weight tensor as FP32, FP16+DEQUANT, INT8_PC+DEQUANT, INT8_PT+DEQUANT, or INT8_DIRECT.

        Returns a FLOAT32 tensor id (except `int8_direct` which returns the INT8 tensor directly).
        """
        w = np.ascontiguousarray(weight_fp32, dtype=np.float32)
        if weight_mode == "fp32":
            return self.add_const(w, name)

        if weight_mode == "fp16_dequant":
            w16 = np.clip(w, -65504.0, 65504.0).astype(np.float16)
            w_id = self.add_const(w16, f"{name or 'w'}_f16")
            return self.dequantize(w_id, name=f"{name or 'w'}_deq")

        if weight_mode in ("int8_pc_dequant", "int8_direct"):
            # Symmetric per-channel INT8 quantization along axis `quant_dim`
            reduce_axes = tuple(i for i in range(w.ndim) if i != quant_dim)
            max_abs = np.max(np.abs(w), axis=reduce_axes)
            scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            reshape_bcast = [w.shape[quant_dim] if i == quant_dim else 1 for i in range(w.ndim)]
            q_arr = np.clip(np.round(w / scales.reshape(reshape_bcast)), -127, 127).astype(np.int8)
            qspec = _QuantSpec(
                scales=scales,
                zero_points=np.zeros((w.shape[quant_dim],), dtype=np.int64),
                quantized_dimension=quant_dim,
            )
            w_id = self.add_const(q_arr, f"{name or 'w'}_i8pc", quant=qspec)
            if weight_mode == "int8_direct":
                return w_id
            return self.dequantize(w_id, name=f"{name or 'w'}_deq")

        if weight_mode == "int8_pt_dequant":
            # Symmetric per-tensor INT8 quantization
            max_abs = float(np.max(np.abs(w)))
            scale = np.array([max(max_abs / 127.0, 1e-8)], dtype=np.float32)
            q_arr = np.clip(np.round(w / scale[0]), -127, 127).astype(np.int8)
            qspec = _QuantSpec(scales=scale, zero_points=np.zeros((1,), dtype=np.int64), quantized_dimension=0)
            w_id = self.add_const(q_arr, f"{name or 'w'}_i8pt", quant=qspec)
            return self.dequantize(w_id, name=f"{name or 'w'}_deq")

        raise ValueError(f"Unknown weight_mode: {weight_mode}")

    def mark_output(self, tid: int, name: Optional[str] = None) -> None:
        if name:
            self._tensors[tid].name = name
        self._outputs.append(tid)

    # ---- Operators ----
    def dequantize(self, x: int, name: Optional[str] = None) -> int:
        y = self.add_tensor(self.tensor_shape(x), TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.DEQUANTIZE,
                version=2,
                inputs=[x],
                outputs=[y],
                options_type=BuiltinOptions.DequantizeOptions,
            )
        )
        return y

    def conv2d(
        self,
        x: int,
        weight_ohwi: np.ndarray,
        bias: Optional[np.ndarray] = None,
        stride_h: int = 1,
        stride_w: int = 1,
        padding: int = Padding.SAME,
        activation: int = Activation.NONE,
        weight_mode: str = "fp32",
        name: Optional[str] = None,
    ) -> int:
        b, h, w, c_in = self.tensor_shape(x)
        c_out, kh, kw, kc = weight_ohwi.shape
        assert kc == c_in, f"Conv2D channel mismatch: {kc} vs {c_in}"
        if padding == Padding.SAME:
            out_h = (h + stride_h - 1) // stride_h
            out_w = (w + stride_w - 1) // stride_w
        else:
            out_h = (h - kh) // stride_h + 1
            out_w = (w - kw) // stride_w + 1

        w_id = self.add_weight_const(weight_ohwi, weight_mode=weight_mode, quant_dim=0, name=f"{name or 'conv'}_w")
        b_arr = np.zeros((c_out,), dtype=np.float32) if bias is None else bias.astype(np.float32)
        b_id = self.add_const(b_arr, f"{name or 'conv'}_b")
        y = self.add_tensor([b, out_h, out_w, c_out], TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.CONV_2D,
                version=1,
                inputs=[x, w_id, b_id],
                outputs=[y],
                options_type=BuiltinOptions.Conv2DOptions,
                options_params={
                    "padding": padding,
                    "stride_w": stride_w,
                    "stride_h": stride_h,
                    "fused_activation_function": activation,
                },
            )
        )
        return y

    def fully_connected(
        self,
        x: int,
        weight_oi: np.ndarray,
        bias: Optional[np.ndarray] = None,
        activation: int = Activation.NONE,
        weight_mode: str = "fp32",
        name: Optional[str] = None,
    ) -> int:
        in_shape = self.tensor_shape(x)
        out_dim, in_dim = weight_oi.shape
        assert in_shape[-1] == in_dim, f"FC dim mismatch: {in_shape[-1]} vs {in_dim}"
        w_id = self.add_weight_const(weight_oi, weight_mode=weight_mode, quant_dim=0, name=f"{name or 'fc'}_w")
        b_arr = np.zeros((out_dim,), dtype=np.float32) if bias is None else bias.astype(np.float32)
        b_id = self.add_const(b_arr, f"{name or 'fc'}_b")
        out_shape = in_shape[:-1] + [out_dim]
        y = self.add_tensor(out_shape, TensorType.FLOAT32, name)
        fc_ver = 9 if weight_mode == "int8_direct" else 5
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.FULLY_CONNECTED,
                version=fc_ver,
                inputs=[x, w_id, b_id],
                outputs=[y],
                options_type=BuiltinOptions.FullyConnectedOptions,
                options_params={
                    "fused_activation_function": activation,
                    "keep_num_dims": True,
                },
            )
        )
        return y

    def add(self, a: int, b: int, out_shape: Optional[Sequence[int]] = None, name: Optional[str] = None) -> int:
        shape = list(out_shape) if out_shape is not None else self._broadcast_shape(self.tensor_shape(a), self.tensor_shape(b))
        y = self.add_tensor(shape, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.ADD,
                version=1,
                inputs=[a, b],
                outputs=[y],
                options_type=BuiltinOptions.AddOptions,
                options_params={"fused_activation_function": Activation.NONE},
            )
        )
        return y

    def sub(self, a: int, b: int, out_shape: Optional[Sequence[int]] = None, name: Optional[str] = None) -> int:
        shape = list(out_shape) if out_shape is not None else self._broadcast_shape(self.tensor_shape(a), self.tensor_shape(b))
        y = self.add_tensor(shape, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.SUB,
                version=1,
                inputs=[a, b],
                outputs=[y],
                options_type=BuiltinOptions.SubOptions,
                options_params={"fused_activation_function": Activation.NONE},
            )
        )
        return y

    def mul(self, a: int, b: int, out_shape: Optional[Sequence[int]] = None, name: Optional[str] = None) -> int:
        shape = list(out_shape) if out_shape is not None else self._broadcast_shape(self.tensor_shape(a), self.tensor_shape(b))
        y = self.add_tensor(shape, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.MUL,
                version=1,
                inputs=[a, b],
                outputs=[y],
                options_type=BuiltinOptions.MulOptions,
                options_params={"fused_activation_function": Activation.NONE},
            )
        )
        return y

    def logistic(self, x: int, name: Optional[str] = None) -> int:
        y = self.add_tensor(self.tensor_shape(x), TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.LOGISTIC,
                version=1,
                inputs=[x],
                outputs=[y],
                options_type=BuiltinOptions.NONE,
            )
        )
        return y

    def silu(self, x: int, name: Optional[str] = None) -> int:
        sig = self.logistic(x, name=f"{name or 'silu'}_sig")
        return self.mul(x, sig, name=name)

    def rsqrt(self, x: int, name: Optional[str] = None) -> int:
        y = self.add_tensor(self.tensor_shape(x), TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.RSQRT,
                version=1,
                inputs=[x],
                outputs=[y],
                options_type=BuiltinOptions.NONE,
            )
        )
        return y

    def mean(self, x: int, axis: int, keep_dims: bool = True, name: Optional[str] = None) -> int:
        in_shape = self.tensor_shape(x)
        rank = len(in_shape)
        norm_axis = axis if axis >= 0 else rank + axis
        axis_id = self.add_const(np.array([norm_axis], dtype=np.int32), f"{name or 'mean'}_axis")
        if keep_dims:
            out_shape = [1 if i == norm_axis else d for i, d in enumerate(in_shape)]
        else:
            out_shape = [d for i, d in enumerate(in_shape) if i != norm_axis]
        y = self.add_tensor(out_shape, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.MEAN,
                version=1,
                inputs=[x, axis_id],
                outputs=[y],
                options_type=BuiltinOptions.ReducerOptions,
                options_params={"keep_dims": keep_dims},
            )
        )
        return y

    def reshape(self, x: int, new_shape: Sequence[int], name: Optional[str] = None) -> int:
        ns = list(new_shape)
        shape_id = self.add_const(np.array(ns, dtype=np.int32), f"{name or 'reshape'}_shape")
        y = self.add_tensor(ns, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.RESHAPE,
                version=1,
                inputs=[x, shape_id],
                outputs=[y],
                options_type=BuiltinOptions.ReshapeOptions,
                options_params={"new_shape": ns},
            )
        )
        return y

    def transpose(self, x: int, perm: Sequence[int], name: Optional[str] = None) -> int:
        in_shape = self.tensor_shape(x)
        out_shape = [in_shape[p] for p in perm]
        perm_id = self.add_const(np.array(perm, dtype=np.int32), f"{name or 'trans'}_perm")
        y = self.add_tensor(out_shape, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.TRANSPOSE,
                version=1,
                inputs=[x, perm_id],
                outputs=[y],
                options_type=BuiltinOptions.TransposeOptions,
            )
        )
        return y

    def gather(self, params: int, indices: int, axis: int = 0, name: Optional[str] = None) -> int:
        ps = self.tensor_shape(params)
        is_ = self.tensor_shape(indices)
        norm_axis = axis if axis >= 0 else len(ps) + axis
        out_shape = ps[:norm_axis] + is_ + ps[norm_axis + 1 :]
        y = self.add_tensor(out_shape, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.GATHER,
                version=1,
                inputs=[params, indices],
                outputs=[y],
                options_type=BuiltinOptions.GatherOptions,
                options_params={"axis": norm_axis, "batch_dims": 0},
            )
        )
        return y

    def resize_nearest_2x(self, x: int, name: Optional[str] = None) -> int:
        b, h, w, c = self.tensor_shape(x)
        size_id = self.add_const(np.array([h * 2, w * 2], dtype=np.int32), f"{name or 'up'}_sz")
        y = self.add_tensor([b, h * 2, w * 2, c], TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.RESIZE_NEAREST_NEIGHBOR,
                version=3,
                inputs=[x, size_id],
                outputs=[y],
                options_type=BuiltinOptions.ResizeNearestNeighborOptions,
                options_params={"align_corners": False, "half_pixel_centers": True},
            )
        )
        return y

    def batch_matmul(self, a: int, b: int, adj_x: bool = False, adj_y: bool = False, name: Optional[str] = None) -> int:
        sa = self.tensor_shape(a)
        sb = self.tensor_shape(b)
        m = sa[-1] if adj_x else sa[-2]
        n = sb[-2] if adj_y else sb[-1]
        out_shape = sa[:-2] + [m, n]
        y = self.add_tensor(out_shape, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.BATCH_MATMUL,
                version=1,
                inputs=[a, b],
                outputs=[y],
                options_type=BuiltinOptions.BatchMatMulOptions,
                options_params={"adj_x": adj_x, "adj_y": adj_y},
            )
        )
        return y

    def softmax(self, x: int, beta: float = 1.0, name: Optional[str] = None) -> int:
        y = self.add_tensor(self.tensor_shape(x), TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.SOFTMAX,
                version=1,
                inputs=[x],
                outputs=[y],
                options_type=BuiltinOptions.SoftmaxOptions,
                options_params={"beta": beta},
            )
        )
        return y

    def split(self, x: int, num_splits: int, axis: int, name: Optional[str] = None) -> List[int]:
        in_shape = self.tensor_shape(x)
        rank = len(in_shape)
        norm_axis = axis if axis >= 0 else rank + axis
        assert in_shape[norm_axis] % num_splits == 0
        axis_id = self.add_const(np.array(norm_axis, dtype=np.int32), f"{name or 'split'}_axis")
        out_shape = list(in_shape)
        out_shape[norm_axis] //= num_splits
        outs = [self.add_tensor(out_shape, TensorType.FLOAT32, f"{name or 'split'}_{i}") for i in range(num_splits)]
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.SPLIT,
                version=1,
                inputs=[axis_id, x],
                outputs=outs,
                options_type=BuiltinOptions.SplitOptions,
                options_params={"num_splits": num_splits},
            )
        )
        return outs

    def concat(self, tensors: Sequence[int], axis: int, name: Optional[str] = None) -> int:
        base_shape = self.tensor_shape(tensors[0])
        rank = len(base_shape)
        norm_axis = axis if axis >= 0 else rank + axis
        out_shape = list(base_shape)
        out_shape[norm_axis] = sum(self.tensor_shape(t)[norm_axis] for t in tensors)
        y = self.add_tensor(out_shape, TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.CONCATENATION,
                version=1,
                inputs=list(tensors),
                outputs=[y],
                options_type=BuiltinOptions.ConcatenationOptions,
                options_params={"axis": norm_axis, "fused_activation_function": Activation.NONE},
            )
        )
        return y

    def gelu(self, x: int, approximate: bool = False, name: Optional[str] = None) -> int:
        y = self.add_tensor(self.tensor_shape(x), TensorType.FLOAT32, name)
        self._ops.append(
            _OpSpec(
                opcode=BuiltinOperator.GELU,
                version=1,
                inputs=[x],
                outputs=[y],
                options_type=BuiltinOptions.GeluOptions,
                options_params={"approximate": approximate},
            )
        )
        return y

    @staticmethod
    def _broadcast_shape(sa: List[int], sb: List[int]) -> List[int]:
        ra, rb = list(reversed(sa)), list(reversed(sb))
        out = []
        for i in range(max(len(ra), len(rb))):
            da = ra[i] if i < len(ra) else 1
            db = rb[i] if i < len(rb) else 1
            assert da == db or da == 1 or db == 1, f"Incompatible broadcast shapes: {sa} vs {sb}"
            out.append(max(da, db))
        return list(reversed(out))

    # ---- Serialization ----
    def _encode_options(self, fbb: FlatBufferBuilder, opt_type: int, params: Dict) -> int:
        if opt_type == BuiltinOptions.NONE:
            return 0
        if opt_type == BuiltinOptions.Conv2DOptions:
            fbb.start_object(6)
            fbb.add_int8(0, params.get("padding", Padding.SAME), 0)
            fbb.add_int32(1, params.get("stride_w", 1), 0)
            fbb.add_int32(2, params.get("stride_h", 1), 0)
            fbb.add_int8(3, params.get("fused_activation_function", Activation.NONE), 0)
            fbb.add_int32(4, params.get("dilation_w_factor", 1), 1)
            fbb.add_int32(5, params.get("dilation_h_factor", 1), 1)
            return fbb.end_object()
        if opt_type == BuiltinOptions.FullyConnectedOptions:
            fbb.start_object(4)
            fbb.add_int8(0, params.get("fused_activation_function", Activation.NONE), 0)
            fbb.add_int8(1, 0, 0)
            fbb.add_bool(2, params.get("keep_num_dims", False), False)
            fbb.add_bool(3, False, False)
            return fbb.end_object()
        if opt_type == BuiltinOptions.SoftmaxOptions:
            fbb.start_object(1)
            fbb.add_float32(0, params.get("beta", 1.0), 0.0)
            return fbb.end_object()
        if opt_type == BuiltinOptions.ConcatenationOptions:
            fbb.start_object(2)
            fbb.add_int32(0, params.get("axis", 0), 0)
            fbb.add_int8(1, params.get("fused_activation_function", Activation.NONE), 0)
            return fbb.end_object()
        if opt_type == BuiltinOptions.AddOptions:
            fbb.start_object(2)
            fbb.add_int8(0, params.get("fused_activation_function", Activation.NONE), 0)
            fbb.add_bool(1, True, True)
            return fbb.end_object()
        if opt_type == BuiltinOptions.SubOptions:
            fbb.start_object(2)
            fbb.add_int8(0, params.get("fused_activation_function", Activation.NONE), 0)
            fbb.add_bool(1, True, True)
            return fbb.end_object()
        if opt_type == BuiltinOptions.MulOptions:
            fbb.start_object(1)
            fbb.add_int8(0, params.get("fused_activation_function", Activation.NONE), 0)
            return fbb.end_object()
        if opt_type == BuiltinOptions.GatherOptions:
            fbb.start_object(2)
            fbb.add_int32(0, params.get("axis", 0), 0)
            fbb.add_int32(1, params.get("batch_dims", 0), 0)
            return fbb.end_object()
        if opt_type == BuiltinOptions.ReshapeOptions:
            ns_off = fbb.create_int32_vector(params["new_shape"])
            fbb.start_object(1)
            fbb.add_uoffset(0, ns_off)
            return fbb.end_object()
        if opt_type in (BuiltinOptions.TransposeOptions, BuiltinOptions.DequantizeOptions, BuiltinOptions.NegOptions):
            fbb.start_object(0)
            return fbb.end_object()
        if opt_type == BuiltinOptions.ReducerOptions:
            fbb.start_object(1)
            fbb.add_bool(0, params.get("keep_dims", False), False)
            return fbb.end_object()
        if opt_type == BuiltinOptions.SplitOptions:
            fbb.start_object(1)
            fbb.add_int32(0, params["num_splits"], 0)
            return fbb.end_object()
        if opt_type == BuiltinOptions.ResizeNearestNeighborOptions:
            fbb.start_object(2)
            fbb.add_bool(0, params.get("align_corners", False), False)
            fbb.add_bool(1, params.get("half_pixel_centers", True), False)
            return fbb.end_object()
        if opt_type == BuiltinOptions.BatchMatMulOptions:
            fbb.start_object(3)
            fbb.add_bool(0, params.get("adj_x", False), False)
            fbb.add_bool(1, params.get("adj_y", False), False)
            fbb.add_bool(2, False, False)
            return fbb.end_object()
        if opt_type == BuiltinOptions.GeluOptions:
            fbb.start_object(1)
            fbb.add_bool(0, params.get("approximate", False), False)
            return fbb.end_object()
        raise ValueError(f"Unsupported BuiltinOptions tag: {opt_type}")

    def serialize(self) -> bytes:
        est_bytes = sum(len(b) for b in self._buffers) + 4 * 1024 * 1024
        fbb = FlatBufferBuilder(max(1024 * 1024, int(est_bytes * 1.15)))

        # 1. Deduplicate OperatorCodes
        opcode_map: Dict[Tuple[int, int], int] = {}
        opcodes_ordered: List[Tuple[int, int]] = []
        op_code_indices: List[int] = []
        for op in self._ops:
            key = (op.opcode, op.version)
            if key not in opcode_map:
                opcode_map[key] = len(opcodes_ordered)
                opcodes_ordered.append(key)
            op_code_indices.append(opcode_map[key])

        opcode_offs: List[int] = []
        for code, ver in opcodes_ordered:
            dep_code = code if code < 127 else 127
            fbb.start_object(4)
            fbb.add_int8(0, dep_code, 0)
            fbb.add_int32(2, ver, 1)
            fbb.add_int32(3, code, 0)
            opcode_offs.append(fbb.end_object())
        opcodes_vec = fbb.create_offset_vector(opcode_offs)

        # 2. Buffers (16-byte aligned for mmap / LiteRT NPU DMA)
        buf_offs: List[int] = []
        for raw in self._buffers:
            if len(raw) > 0:
                data_off = fbb.create_byte_vector(raw, force_align=16)
                fbb.start_object(1)
                fbb.add_uoffset(0, data_off)
                buf_offs.append(fbb.end_object())
            else:
                fbb.start_object(0)
                buf_offs.append(fbb.end_object())
        buffers_vec = fbb.create_offset_vector(buf_offs)

        # 3. Tensors (including optional QuantizationParameters)
        tensor_offs: List[int] = []
        for t in self._tensors:
            shape_off = fbb.create_int32_vector(t.shape)
            name_off = fbb.create_str(t.name)
            quant_off = 0
            if t.quant is not None:
                sc_off = fbb.create_float32_vector(t.quant.scales)
                zp_off = fbb.create_int64_vector(t.quant.zero_points)
                fbb.start_object(7)
                fbb.add_uoffset(2, sc_off)
                fbb.add_uoffset(3, zp_off)
                fbb.add_int32(6, t.quant.quantized_dimension, 0)
                quant_off = fbb.end_object()

            fbb.start_object(9)
            fbb.add_uoffset(0, shape_off)
            fbb.add_int8(1, t.dtype, 0)
            fbb.add_uint32(2, t.buffer_idx, 0)
            fbb.add_uoffset(3, name_off)
            if quant_off != 0:
                fbb.add_uoffset(4, quant_off)
            fbb.add_bool(8, True, False)  # has_rank = true
            tensor_offs.append(fbb.end_object())
        tensors_vec = fbb.create_offset_vector(tensor_offs)

        # 4. Operators
        op_offs: List[int] = []
        for op, oc_idx in zip(self._ops, op_code_indices):
            in_off = fbb.create_int32_vector(op.inputs)
            out_off = fbb.create_int32_vector(op.outputs)
            opt_off = self._encode_options(fbb, op.options_type, op.options_params)
            fbb.start_object(5)
            fbb.add_uint32(0, oc_idx, 0)
            fbb.add_uoffset(1, in_off)
            fbb.add_uoffset(2, out_off)
            fbb.add_uint8(3, op.options_type, 0)
            if opt_off != 0:
                fbb.add_uoffset(4, opt_off)
            op_offs.append(fbb.end_object())
        ops_vec = fbb.create_offset_vector(op_offs)

        # 5. SubGraph
        sg_in_off = fbb.create_int32_vector(self._inputs)
        sg_out_off = fbb.create_int32_vector(self._outputs)
        sg_name_off = fbb.create_str("main")
        fbb.start_object(5)
        fbb.add_uoffset(0, tensors_vec)
        fbb.add_uoffset(1, sg_in_off)
        fbb.add_uoffset(2, sg_out_off)
        fbb.add_uoffset(3, ops_vec)
        fbb.add_uoffset(4, sg_name_off)
        subgraph_off = fbb.end_object()
        subgraphs_vec = fbb.create_offset_vector([subgraph_off])

        # 6. SignatureDef ("serving_default")
        sig_in_maps: List[int] = []
        for tid in self._inputs:
            n_off = fbb.create_str(self._tensors[tid].name)
            fbb.start_object(2)
            fbb.add_uoffset(0, n_off)
            fbb.add_uint32(1, tid, 0)
            sig_in_maps.append(fbb.end_object())
        sig_in_vec = fbb.create_offset_vector(sig_in_maps)

        sig_out_maps: List[int] = []
        for tid in self._outputs:
            n_off = fbb.create_str(self._tensors[tid].name)
            fbb.start_object(2)
            fbb.add_uoffset(0, n_off)
            fbb.add_uint32(1, tid, 0)
            sig_out_maps.append(fbb.end_object())
        sig_out_vec = fbb.create_offset_vector(sig_out_maps)

        sig_key_off = fbb.create_str("serving_default")
        fbb.start_object(5)
        fbb.add_uoffset(0, sig_in_vec)
        fbb.add_uoffset(1, sig_out_vec)
        fbb.add_uoffset(2, sig_key_off)
        fbb.add_uint32(4, 0, 0)
        sig_def_off = fbb.end_object()
        sig_defs_vec = fbb.create_offset_vector([sig_def_off])

        # 7. Root Model
        desc_off = fbb.create_str(self.description)
        fbb.start_object(8)
        fbb.add_uint32(0, 3, 0)
        fbb.add_uoffset(1, opcodes_vec)
        fbb.add_uoffset(2, subgraphs_vec)
        fbb.add_uoffset(3, desc_off)
        fbb.add_uoffset(4, buffers_vec)
        fbb.add_uoffset(7, sig_defs_vec)
        model_off = fbb.end_object()

        return fbb.finish(model_off, b"TFL3")
