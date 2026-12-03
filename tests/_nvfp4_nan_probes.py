"""Pinned vLLM scaled_fp4_quant NaN and Inf probe vectors measured on NVIDIA GB10 (sm_121).

Measured verbatim on 2026-12-03 via Flux GB10 jobs:
  - f6Ah4aedvrb (sparky): localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705... (vLLM 0.30.1rc1.dev336)
  - f6AiF6McwM9, f6Au7nBvVGb (sparklina): both
    - localhost/prismaquant/spark-vllm-nccl230@sha256:f8dbe1a0... (vLLM 0.28.1rc1.dev397)
    - localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705... (vLLM 0.30.1rc1.dev336)

Both images and both dtypes (bfloat16 and float16; note bf16_hex_to_fp16_bits maps NaNs
to FP16 quiet NaNs, so signaling NaNs 0x7f81/0xff81 are exercised on bfloat16 while
float16 exercises quiet NaNs) emitted bitwise-identical scale bytes and E2M1 nibbles on
every vector below.
"""
from __future__ import annotations

import struct

_BASE_TAIL = (
    "0x3f80", "0xbf80", "0x0000", "0x8000", "0x40c0", "0xc0c0", "0x3f00", "0xbf00",
    "0x4000", "0xc000", "0x4040", "0xc040", "0x4080", "0xc080", "0x3fc0",
)
_UNDERFLOW_POS = "0x3ac0"  # 6 * 2^-12 (amax / 6 = 2^-12, below UE4M3 underflow tie 2^-10)
_UNDERFLOW_NEG = "0xbac0"  # -6 * 2^-12
_OVER_POS = "0x4540"  # 3072.0 (amax / 6 = 512 > 448)
_OVER_NEG = "0xc540"  # -3072.0
_G1 = "0x3f800000"    # 1.0f
_G1P5 = "0x3fc00000"  # 1.5f


def bf16_hex_to_fp16_bits(token: str) -> int:
    """Convert one BF16 hex word from VLLM_SM121_NAN_PROBES to its matching FP16 bits.

    Maps any BF16 NaN (quiet or signaling) to a signed FP16 quiet NaN preserving low payload bits.
    """
    bits = int(token, 16)
    if (bits & 0x7FFF) > 0x7F80:
        return (bits & 0x8000) | 0x7E00 | (bits & 0x003F)
    if (bits & 0x7FFF) == 0x7F80:
        return (bits & 0x8000) | 0x7C00
    value = struct.unpack(">f", struct.pack(">I", bits << 16))[0]
    return struct.unpack(">H", struct.pack(">e", value))[0]


VLLM_SM121_NAN_PROBES: tuple[dict, ...] = (
    {
        "id": "nan_lane0_pos_qnan_g1",
        "global_scale": _G1,
        "input": ["0x7fc0", *_BASE_TAIL],
        "stored_scale": 0x38,
        "codes": [7, 2, 10, 0, 8, 7, 15, 1, 9, 4, 12, 5, 13, 6, 14, 3],
    },
    {
        "id": "nan_lane0_pos_qnan_g1p5",
        "global_scale": _G1P5,
        "input": ["0x7fc0", *_BASE_TAIL],
        "stored_scale": 0x3C,
        "codes": [7, 2, 10, 0, 8, 7, 15, 1, 9, 4, 12, 5, 13, 6, 14, 3],
    },
    {
        "id": "nan_lane0_neg_qnan_g1",
        "global_scale": _G1,
        "input": ["0xffc0", *_BASE_TAIL],
        "stored_scale": 0x38,
        "codes": [7, 2, 10, 0, 8, 7, 15, 1, 9, 4, 12, 5, 13, 6, 14, 3],
    },
    {
        "id": "nan_lane0_payload_g1",
        "global_scale": _G1,
        "input": ["0x7f81", *_BASE_TAIL],
        "stored_scale": 0x38,
        "codes": [7, 2, 10, 0, 8, 7, 15, 1, 9, 4, 12, 5, 13, 6, 14, 3],
    },
    {
        "id": "nan_lane0_neg_payload_g1",
        "global_scale": _G1,
        "input": ["0xff81", *_BASE_TAIL],
        "stored_scale": 0x38,
        "codes": [7, 2, 10, 0, 8, 7, 15, 1, 9, 4, 12, 5, 13, 6, 14, 3],
    },
    {
        "id": "nan_lane1_g1",
        "global_scale": _G1,
        "input": [_BASE_TAIL[0], "0x7fc0", *_BASE_TAIL[1:]],
        "stored_scale": 0x38,
        "codes": [2, 7, 10, 0, 8, 7, 15, 1, 9, 4, 12, 5, 13, 6, 14, 3],
    },
    {
        "id": "nan_lane7_g1",
        "global_scale": _G1,
        "input": [*_BASE_TAIL[:7], "0x7fc0", *_BASE_TAIL[7:]],
        "stored_scale": 0x38,
        "codes": [2, 10, 0, 8, 7, 15, 1, 7, 9, 4, 12, 5, 13, 6, 14, 3],
    },
    {
        "id": "nan_lane15_g1",
        "global_scale": _G1,
        "input": [*_BASE_TAIL, "0x7fc0"],
        "stored_scale": 0x38,
        "codes": [2, 10, 0, 8, 7, 15, 1, 9, 4, 12, 5, 13, 6, 14, 3, 7],
    },
    {
        "id": "nan_all_pos_g1",
        "global_scale": _G1,
        "input": ["0x7fc0"] * 16,
        "stored_scale": 0x7F,
        "codes": [7] * 16,
    },
    {
        "id": "nan_all_neg_g1",
        "global_scale": _G1,
        "input": ["0xffc0"] * 16,
        "stored_scale": 0x7F,
        "codes": [7] * 16,
    },
    {
        "id": "nan_all_mixed_g1p5",
        "global_scale": _G1P5,
        "input": ["0x7fc0", "0xffc0", "0x7f81", "0xff81"] * 4,
        "stored_scale": 0x7F,
        "codes": [7] * 16,
    },
    {
        "id": "nan_pos_with_zeros_g1",
        "global_scale": _G1,
        "input": ["0x7fc0", "0x0000", "0x8000", *(["0x0000"] * 13)],
        "stored_scale": 0x00,
        "codes": [7, 0, 8, *([0] * 13)],
    },
    {
        "id": "nan_neg_with_zeros_g1",
        "global_scale": _G1,
        "input": ["0xffc0", "0x0000", "0x8000", *(["0x0000"] * 13)],
        "stored_scale": 0x00,
        "codes": [7, 0, 8, *([0] * 13)],
    },
    {
        "id": "nan_with_underflow_g1",
        "global_scale": _G1,
        "input": ["0x7fc0", "0xffc0", _UNDERFLOW_POS, _UNDERFLOW_NEG, *(["0x0000"] * 12)],
        "stored_scale": 0x00,
        "codes": [7, 7, 0, 8, *([0] * 12)],
    },
    {
        "id": "nan_with_overflow_g1",
        "global_scale": _G1,
        "input": ["0x7fc0", "0xffc0", _OVER_POS, _OVER_NEG, *(["0x0000"] * 12)],
        "stored_scale": 0x7E,
        "codes": [7, 7, 7, 15, *([0] * 12)],
    },
    {
        "id": "nan_with_posinf_g1",
        "global_scale": _G1,
        "input": ["0x7fc0", "0x7f80", *_BASE_TAIL[1:]],
        "stored_scale": 0x7E,
        "codes": [7, 7, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0],
    },
    {
        "id": "posinf_lane0_g1",
        "global_scale": _G1,
        "input": ["0x7f80", *_BASE_TAIL],
        "stored_scale": 0x7E,
        "codes": [7, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0],
    },
    {
        "id": "neginf_lane0_g1",
        "global_scale": _G1,
        "input": ["0xff80", *_BASE_TAIL],
        "stored_scale": 0x7E,
        "codes": [15, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0],
    },
)
