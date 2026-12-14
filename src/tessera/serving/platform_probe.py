"""Name the platform of a device and the compiler flags of a platform, with no contract and no build."""
from ..arithmetic_models import GFX_ARCH_RE as _GFX_TOKEN, PlatformTokenError, cuda_capability_token, validate_platform_token


def _torch(torch=None):
    if torch is None:
        import torch
    return torch


def backend(torch=None) -> str:
    """``"hip"`` iff this torch is a ROCm build, else ``"cuda"``.

    ``torch.version.hip`` is the whole test.  It is set on every ROCm wheel
    and unset on every CUDA one, it needs no device, and it is what torch's
    own ``cpp_extension`` keys ``IS_HIP_EXTENSION`` on -- so this answer and
    the answer the build path takes cannot disagree.
    """
    version = getattr(_torch(torch), "version", None)
    return "hip" if getattr(version, "hip", None) else "cuda"


def capability_token(capability) -> str:
    """``(12, 1)`` -> ``"sm_121"``.  CUDA only, by construction.

    Never call this with a HIP device's capability: gfx1201 answers
    ``(12, 0)`` and would mint ``sm_120``, a real NVIDIA platform.
    """
    major, minor = capability
    return cuda_capability_token(int(major), int(minor))


def gcn_arch_token(gcn_arch_name: str) -> str:
    """``"gfx1201:sramecc+:xnack-"`` -> ``"gfx1201"``.

    ROCm reports a device's architecture with its optional target features
    appended after colons.  Those features change the code object, not the
    platform, and ``--offload-arch`` takes the bare architecture; the contract
    keys on the bare architecture too.  Two boxes holding the same silicon
    report different suffixes depending on how the runtime was configured, so
    a key carrying them would join to no contract platform entry.

    An arch name that is not a ``gfx`` token is an error here rather than a
    silently truncated key: this is the only identity the build and the
    certification harness (``tools/tessera_attest.py``) read, and a guess is
    worse than a refusal.
    """
    if not isinstance(gcn_arch_name, str):
        raise PlatformTokenError(
            f"gcnArchName must be a string, got {type(gcn_arch_name).__name__}; "
            "the platform key is the architecture ROCm names, never a capability tuple")
    token = gcn_arch_name.split(":", 1)[0].strip()
    if not _GFX_TOKEN.match(token):
        raise PlatformTokenError(
            f"{gcn_arch_name!r} is not an AMD arch name (parsed {token!r}); a platform "
            "token is read from torch's gcnArchName and never guessed from anything "
            "else -- expected a gfx architecture such as 'gfx1201'")
    return token


def _cuda_device(device, torch):
    """Keep explicit CUDA devices intact for PyTorch platform probes."""
    if device is not None:
        if isinstance(device, str):
            device = torch.device(device)
        if type(device) is int:
            return device
        if getattr(device, "type", None) != "cuda":
            raise ValueError(f"Expected a cuda device, but got: {device}")
        if device.index is not None:
            return device
    cuda = torch.cuda
    current = getattr(cuda, "current_device", None)
    available = getattr(cuda, "is_available", None)
    return current() if current and (not available or available()) else 0


def probed_platform_token(device=None, torch=None) -> str:
    """The token of the device this process actually has, ignoring the override.

    This is the value telemetry reports and the value a loader compares a
    build against.  On HIP it reads ``gcnArchName``; the capability is never
    consulted, so a torch whose ``get_device_capability`` raises still gets a
    correct answer.
    """
    torch = _torch(torch)
    device = _cuda_device(device, torch)
    if backend(torch) == "hip":
        properties = torch.cuda.get_device_properties(device)
        name = getattr(properties, "gcnArchName", None)
        if name is None:
            raise PlatformTokenError(
                "this ROCm torch reports no gcnArchName for device "
                f"{device}; the platform key has no honest source, and the compute "
                "capability is not one (gfx1201 and sm_120 both answer (12, 0))")
        return gcn_arch_token(name)
    return capability_token(torch.cuda.get_device_capability(device))


def offload_flags(token: str, *, joined: bool = False, arch_specific: bool = False) -> list[str]:
    """The compiler flags that pin a build to one platform.

    CUDA gets the ``-gencode`` pair, architecture-GENERIC (no ``a`` suffix):
    the decoders use no architecture-conditional tensor-core instruction, and
    an ``a`` binary refuses to load on any other capability at all.  ``joined``
    returns the single-argument spelling ``-gencode=arch=...`` that the NVFP4
    loader has always passed, so neither loader's flag bytes move.

    ``arch_specific`` asks for the ``a`` pair (``compute_121a``/``sm_121a``)
    instead.  It is for a library that emits an architecture-specific
    instruction -- the block-scaled FP4 MMA, ``mma.sync ... kind::mxf4nvf4``,
    which ptxas refuses for the generic ``compute_121`` -- and only for it:
    the build is still keyed on the plain token, and the binary loads on that
    one capability, which is the only one a per-platform JIT build serves.
    HIP has no such suffix and refuses the request by name.

    HIP gets ``--offload-arch=<token>``. :func:`pin_build_arch` sets
    torch's own architecture flag to the same token.
    """
    validate_platform_token(token, "offload_flags(token)")
    if token.startswith("gfx"):
        if arch_specific:
            raise PlatformTokenError(
                f"{token} has no architecture-specific (``a``) target; the request is "
                "for an NVIDIA instruction a HIP build cannot emit")
        return [f"--offload-arch={token}"]
    digits = token[len("sm_"):] + ("a" if arch_specific else "")
    arch = f"arch=compute_{digits},code=sm_{digits}"
    return [f"-gencode={arch}"] if joined else ["-gencode", arch]
