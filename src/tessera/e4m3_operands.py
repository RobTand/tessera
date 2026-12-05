"""Select CUDA E4M3 operand precision and match decoders to supported platforms."""
import os

from .errors import GrammarError
from .rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS, is_rdna_regdirect_decoder
from .regdirect_launch import REGDIRECT_T2_PAIR, REGDIRECT_T2_PLATFORM

E2M1_MMA_PLATFORMS: tuple[str, ...] = ("sm_120", "sm_121")
NVFP4_T2_PLATFORM: str = "sm_121"
#: Minimum NVIDIA compute capability that TesseraConfig declares to vLLM.
CUDA_PLUGIN_MIN_CAPABILITY: int = 89
E4M3_MMA_MIN_CAPABILITY: tuple[int, int] = (8, 9)
E4M3_MMA_MIN_SM: int = 10 * E4M3_MMA_MIN_CAPABILITY[0] + E4M3_MMA_MIN_CAPABILITY[1]


def platform_uses_fp16_e4m3_operands(token: str | None) -> bool:
    """Return true for NVIDIA platforms below native E4M3 MMA support."""
    return bool(token and token.startswith("sm_") and int(token[3:]) < E4M3_MMA_MIN_SM)


#: Automatic selection uses native E4M3 MMA from sm_89 and FP16 MMA on Ampere.
#: Offline plans use --target-platform when supplied. Without a target, auto prices native E4M3 MMA.
ENV_E4M3_MMA = "TESSERA_FUSED_E4M3_MMA"
E4M3_MMA_CHOICES = ("auto", "f16", "e4m3")
E4M3_MMA_DEFAULT = "auto"


def library_for(family: str, token: str | None = None) -> str:
    """Select the fused window library for the device token or the optional offline --target-platform."""
    if family == "e2m1" and token is not None and token not in E2M1_MMA_PLATFORMS:
        raise ValueError(f"the E2M1 library's block-scaled mma.sync needs {' or '.join(E2M1_MMA_PLATFORMS)}, "
                         f"got {token}")
    if family != "e4m3":
        return family
    choice = os.environ.get(ENV_E4M3_MMA, E4M3_MMA_DEFAULT)
    if choice not in E4M3_MMA_CHOICES:
        raise GrammarError(f"{ENV_E4M3_MMA}={choice!r}; one of {E4M3_MMA_CHOICES}")
    if choice == "f16":
        return "e4m3"
    if platform_uses_fp16_e4m3_operands(token):
        if choice != "auto":
            raise ValueError(f"{ENV_E4M3_MMA}={choice} requires sm_{E4M3_MMA_MIN_SM} or later, got {token}")
        return "e4m3"
    return "e4m3mma"


DENSE_F16_DECODER = "native_window_gemm_f16"
COMPACT_F16_DECODER = "native_window_moe_compact_f16"
#: Triton dense fallback decoders selectable on RDNA when a one-term wire fails RDNA admission.
TRITON_DENSE_FALLBACK_DECODERS: frozenset[str] = frozenset({
    "native_window_gemm",
    "native_window_gemm_bf16",
})
_FP16_OPERANDS = {
    "native_window_gemm": False, DENSE_F16_DECODER: True,
    "native_window_moe_compact": False, COMPACT_F16_DECODER: True,
}


def decoder_matches_platform(decoder: str, platform: str | None) -> bool:
    """Accept either stamp when a trace omits the platform."""
    if is_rdna_regdirect_decoder(decoder):
        return not platform or platform in RDNA_REGDIRECT_PLATFORMS
    if platform and platform.startswith("gfx"):
        return platform in RDNA_REGDIRECT_PLATFORMS and decoder in TRITON_DENSE_FALLBACK_DECODERS
    if decoder == REGDIRECT_T2_PAIR[1]:
        return not platform or platform == REGDIRECT_T2_PLATFORM
    tokens = decoder.split("_")
    if "e2m1" in tokens:
        if "t2" in tokens:
            return not platform or platform == NVFP4_T2_PLATFORM
        return not platform or platform in E2M1_MMA_PLATFORMS
    if "e4m3mma" in tokens:
        return not platform_uses_fp16_e4m3_operands(platform)
    fp16 = _FP16_OPERANDS.get(decoder)
    return fp16 is None or not platform or fp16 == platform_uses_fp16_e4m3_operands(platform)
