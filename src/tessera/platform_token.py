"""The canonical CUDA and ROCm platform token grammar."""
import re

GFX_ARCH_RE = re.compile(r"\Agfx[0-9a-f]+\Z")


class PlatformTokenError(ValueError):
    """A platform token that no build may be keyed on."""


def validate_platform_token(token: object, where: str = "target_platform") -> str:
    if not isinstance(token, str) or not (re.fullmatch(r"sm_[0-9]+", token) or GFX_ARCH_RE.fullmatch(token)):
        raise PlatformTokenError(
            f"{where} must be a platform token -- 'sm_121' or 'gfx1201' -- got {token!r}. "
            "A compute-capability tuple is not a token: gfx1201 and sm_120 both report "
            "(12, 0), so a build keyed on one would be shared by two platforms.")
    return token
