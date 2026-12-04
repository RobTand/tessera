"""Select the operand precision for CUDA E4M3 kernels."""
from .regdirect_launch import REGDIRECT_T2_PAIR, REGDIRECT_T2_PLATFORM

E4M3_MMA_MIN_CAPABILITY: tuple[int, int] = (8, 9)
E4M3_MMA_MIN_SM: int = 10 * E4M3_MMA_MIN_CAPABILITY[0] + E4M3_MMA_MIN_CAPABILITY[1]


def platform_uses_fp16_e4m3_operands(token: str | None) -> bool:
    """Return true for NVIDIA platforms below native E4M3 MMA support."""
    return bool(token and token.startswith("sm_") and int(token[3:]) < E4M3_MMA_MIN_SM)


DENSE_F16_DECODER = "native_window_gemm_f16"
COMPACT_F16_DECODER = "native_window_moe_compact_f16"
_FP16_OPERANDS = {
    "native_window_gemm": False, DENSE_F16_DECODER: True,
    "native_window_moe_compact": False, COMPACT_F16_DECODER: True,
}


def decoder_matches_platform(decoder: str, platform: str | None) -> bool:
    """Accept either stamp when a trace omits the platform."""
    if decoder == REGDIRECT_T2_PAIR[1]:
        return not platform or platform == REGDIRECT_T2_PLATFORM
    if "e4m3mma" in decoder.split("_"):
        return not platform_uses_fp16_e4m3_operands(platform)
    fp16 = _FP16_OPERANDS.get(decoder)
    return fp16 is None or not platform or fp16 == platform_uses_fp16_e4m3_operands(platform)
