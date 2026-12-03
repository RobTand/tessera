"""Select the operand precision for CUDA E4M3 kernels."""
E4M3_MMA_MIN_CAPABILITY: tuple[int, int] = (8, 9)
E4M3_MMA_MIN_SM: int = 10 * E4M3_MMA_MIN_CAPABILITY[0] + E4M3_MMA_MIN_CAPABILITY[1]


def platform_uses_fp16_e4m3_operands(token: str | None) -> bool:
    """Return true for NVIDIA platforms below native E4M3 MMA support."""
    return bool(token and token.startswith("sm_") and int(token[3:]) < E4M3_MMA_MIN_SM)
