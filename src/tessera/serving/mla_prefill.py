"""Build/load the recovered single-shape kernel using Tessera's toolchain resolver.

Two entry points, one build recipe:

* :class:`MlaPrefillBuild` is the build owner. Every caller -- a CPU-only
  container build and a later numerical run -- resolves the same source, flags,
  toolchain, includes, build id and retained DSO through it, so a CPU-built
  artifact is the one the run selects.
* :class:`MlaPrefillLibrary` is the runtime path: it keeps the CUDA-device/SM121
  gate and binds the retained DSO with ctypes.
"""
from __future__ import annotations
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import torch
from torch.utils.cpp_extension import load
from tessera.errors import GrammarError
from tessera.kernel_buffers import require_kernel_buffers
from tessera.serving import ext

FLAGS = ['-std=c++17','--threads','1','-use_fast_math','-DTESSERA_MLA_DECLARED_FAST_MATH=1','-O3',
         '-gencode=arch=compute_121a,code=sm_121a','-static-global-template-stub=false',
         '--expt-relaxed-constexpr','-DFLASHINFER_ENABLE_F16','-DFLASHINFER_ENABLE_BF16',
         '-DFLASHINFER_ENABLE_FP8_E4M3','-DFLASHINFER_ENABLE_FP8_E5M2','-DFLASHINFER_ENABLE_FP8_E8M0',
         '-DFLASHINFER_ENABLE_FP4_E2M1','-DNDEBUG']

#: Experiment-only build selectors. NOT serving flags: the default build has
#: TESSERA_MLA_P0_BUFFERS=0 and is the shipped L0 kernel. Each selection is
#: folded into the build identity, so two selections never share a cached .so.
MUTATION_FLAG = '-DTESSERA_MLA_MASK_GATE_DROP_LAST=1'
P0_BUFFERS_FLAG = '-DTESSERA_MLA_P0_BUFFERS=1'
P0_WRONG_PASS_FLAG = '-DTESSERA_MLA_P0_WRONG_PASS=1'

#: The loader's exact compiler gate. Printing a version is not enforcement.
REQUIRED_NVCC = re.compile(r'V13\.0\.88\b')
MODULE_PREFIX = 'tessera_mla_prefill_'


def select_flags(*, mutation=False, p0_buffers=False, p0_wrong_pass=False) -> list:
    """The build flags for one selection. The wrong-pass mutant is defined only
    as a coupling of the pass-buffer schedule, so it requires p0_buffers."""
    if any(type(value) is not bool for value in (mutation, p0_buffers, p0_wrong_pass)):
        raise ValueError('MLA build selectors must be exact booleans')
    if mutation and (p0_buffers or p0_wrong_pass):
        raise ValueError('mask-drop and pass-buffer experiments are separate selections')
    if p0_wrong_pass and not p0_buffers:
        raise ValueError('p0_wrong_pass is an experiment mutant of p0_buffers; set both')
    flags = list(FLAGS)
    if mutation:
        flags.append(MUTATION_FLAG)
    if p0_buffers:
        flags.append(P0_BUFFERS_FLAG)
    if p0_wrong_pass:
        flags.append(P0_WRONG_PASS_FLAG)
    return flags


def resolve_toolchain():
    """The exact nvcc the build uses, with the loader's version gate enforced."""
    report = ext.toolchain_report(torch)
    nvcc = ext._nvcc_for_build()
    if not nvcc or not report['complete']:
        raise RuntimeError('requires the complete resolved CUDA/ninja toolchain')
    nvcc = str(Path(nvcc).resolve())
    version = subprocess.check_output([nvcc, '--version'], text=True)
    if not REQUIRED_NVCC.search(version):
        raise RuntimeError('requires nvcc13.0.88: ' + version)
    ext._resolve_ninja()
    return nvcc, version


class Identity(ctypes.Structure):
    _fields_ = [(name,ctypes.c_int) for name in ['abi','cudacc_major','cudacc_minor','cudacc_build',
                'declared_fast_math','block_threads','heads','tile_entries','model','groups']] + [
                ('stock_smem',ctypes.c_longlong),('l0_smem',ctypes.c_longlong)]

class MlaPrefillBuild:
    """The one build owner.

    Produces (and retains) the DSO ``MlaPrefillLibrary`` will load, using the
    canonical FlashInfer/CCCL includes and the toolchain resolver. It does not
    check for a CUDA device: a build may happen on a CPU box. The device gate
    lives in the runtime class, the only path that runs the kernel.
    """

    def __init__(self, build_directory, *, mutation=False, p0_buffers=False,
                 p0_wrong_pass=False, require_retained=False, retained_manifest_sha256=None):
        from tessera.load_built import refuse_build
        refuse_build("tessera_mla_prefill")
        from flashinfer.jit.env import FLASHINFER_INCLUDE_DIR, CCCL_INCLUDE_DIRS
        self.flags = select_flags(mutation=mutation, p0_buffers=p0_buffers,
                                  p0_wrong_pass=p0_wrong_pass)
        if retained_manifest_sha256 is not None and (not require_retained or
                not isinstance(retained_manifest_sha256, str) or
                re.fullmatch('[0-9a-f]{64}', retained_manifest_sha256) is None):
            raise ValueError('a retained manifest SHA-256 requires retained-only loading')
        self.retained_manifest_sha256 = retained_manifest_sha256
        if build_directory is None:
            from torch.utils.cpp_extension import _get_build_directory
            build_directory = _get_build_directory('tessera_mla_prefill', verbose=False)
        self.build_directory = str(Path(build_directory).resolve())
        self.nvcc, self.nvcc_version = resolve_toolchain()
        self.source = Path(ext.native_source_path(MODULE_PREFIX))
        self.source_sha256 = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.build_id = hashlib.sha256((self.source_sha256 + repr(self.flags)).encode()).hexdigest()
        self.name = f'{MODULE_PREFIX}{self.build_id[:16]}'
        self.library_path = Path(self.build_directory) / f'{self.name}.so'
        includes = [str(Path(p).resolve()) for p in CCCL_INCLUDE_DIRS] + [
            str(Path(FLASHINFER_INCLUDE_DIR).resolve())]
        header = Path(FLASHINFER_INCLUDE_DIR) / (
            'flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh')
        self.inputs = {
            'source_sha256': self.source_sha256, 'flags': list(self.flags),
            'nvcc_version': self.nvcc_version, 'nvcc_sha256': _sha256(Path(self.nvcc)),
            'include_roots': includes, 'stock_prefill_header_sha256': _sha256(header),
            # The experiment wrapper binds these roots inside its immutable
            # image. This declaration is provenance, not a host attestation.
            'declared_image': os.environ.get('TESSERA_CENSUS_RUNTIME_IMAGE'),
            'torch_version': torch.__version__,
            'mutation': mutation, 'p0_buffers': p0_buffers, 'p0_wrong_pass': p0_wrong_pass,
        }
        self.path = str(self.library_path)
        if not self.manifest_path.exists():
            if require_retained:
                raise RuntimeError(f'missing retained MLA build: {self.manifest_path}')
            directory = self.library_path.parent
            directory.mkdir(parents=True, exist_ok=True)
            # All selectors write the same build.ninja and object file.
            with (directory / 'mla.build.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not self.manifest_path.exists():
                    self._build()
        self.manifest = self._read_retained()

    def _build(self):
        built = load(name=self.name, sources=[str(self.source)], build_directory=self.build_directory,
                     extra_include_paths=self.inputs['include_roots'], extra_cuda_cflags=self.flags,
                     extra_cflags=['-O3'], is_python_module=False, verbose=True)
        if Path(built).resolve() != self.library_path.resolve():
            raise RuntimeError('JIT returned a library outside the declared identity')
        ninja = Path(self.build_directory) / 'build.ninja'
        ninja_bytes = ninja.read_bytes()
        if self.name.encode('utf-8') not in ninja_bytes:
            raise RuntimeError(f'build.ninja does not describe {self.name}; refusing stale recipe')
        # Torch writes one build.ninja per directory. Retain the recipe under
        # its existing build ID so another selector cannot invalidate this DSO.
        recipe = Path(self.build_directory) / f'{self.name}.ninja'
        recipe.write_bytes(ninja_bytes)
        manifest = {
            'schema': 'tessera.mla_prefill.build.v1',
            **self.inputs,
            'source': str(self.source),
            'fast_math_evidence': 'explicit build declaration, not a compiler predicate',
            'nvcc': self.nvcc,
            'ninja_sha256': _sha256(recipe),
            'build_id': self.build_id, 'name': self.name,
            'library': str(self.library_path),
            'library_bytes': self.library_path.stat().st_size,
            'library_sha256': _sha256(self.library_path),
        }
        temporary = self.manifest_path.with_suffix('.tmp')
        try:
            with temporary.open('w') as handle:
                handle.write(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, self.manifest_path)
        finally:
            temporary.unlink(missing_ok=True)

    @property
    def manifest_path(self) -> Path:
        return Path(self.build_directory) / f'{self.name}.manifest.json'

    def _read_retained(self):
        """Refuse drift BEFORE loading or rebuilding an existing executable."""
        with self.manifest_path.open('rb') as handle:
            raw = handle.read(65537)
        if len(raw) > 65536:
            raise RuntimeError('retained MLA manifest exceeds 64KiB')
        if (self.retained_manifest_sha256 is not None and
                hashlib.sha256(raw).hexdigest() != self.retained_manifest_sha256):
            raise RuntimeError('retained MLA manifest SHA-256 mismatch')
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or manifest.get('schema') != 'tessera.mla_prefill.build.v1':
            raise RuntimeError('unrecognized retained MLA build manifest')
        for key, value in self.inputs.items():
            if manifest.get(key) != value:
                raise RuntimeError(f'retained MLA build input drift: {key}')
        if (manifest.get('build_id'), manifest.get('name'), manifest.get('library')) != (
                self.build_id, self.name, str(self.library_path)):
            raise RuntimeError('retained MLA build path/selection mismatch')
        if (self.library_path.stat().st_size != manifest.get('library_bytes')
                or _sha256(self.library_path) != manifest.get('library_sha256')
                or _sha256(Path(self.build_directory) / f'{self.name}.ninja') != manifest.get('ninja_sha256')):
            raise RuntimeError('retained MLA executable/build recipe drift')
        return manifest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_launch_layout(variant, q, kv, indices, out, lse):
    if q.ndim != 3 or q.shape[1:] != (32, 512) or not 0 < q.shape[0] < 2**31:
        raise GrammarError("q must have shape [tokens, 32, 512] with a positive int32 token count")
    if kv.ndim != 3 or kv.shape[1:] != (64, 656) or not kv.shape[0]:
        raise GrammarError("kv must contain pages of 64 rows of 656 bytes")
    if (indices.ndim != 2 or indices.shape[0] != q.shape[0]
            or not 0 < indices.shape[1] <= 64 * 64 or indices.shape[1] % 64):
        raise GrammarError("indices must have one row per token and 1 to 64 tiles of 64 indices")
    if out.shape != q.shape:
        raise GrammarError("out must have the same shape as q")
    if lse.shape != q.shape[:2] or lse.stride(1) != 1 or lse.stride(0) < q.shape[1]:
        raise GrammarError("lse must have one row per token with 32 adjacent heads and a row pitch of at least 32")

    for name, tensor, dtype, alignment in (
        ("q", q, torch.bfloat16, 16), ("kv", kv, torch.uint8, 16),
        ("indices", indices, torch.int32, 16 if variant == 1 else 4),
        ("out", out, torch.bfloat16, 16), ("lse", lse, torch.float32, 4),
    ):
        if tensor.device.type != "cuda" or tensor.device != q.device or tensor.dtype != dtype:
            raise GrammarError(f"{name} must be {dtype} on the query CUDA device")
        if name != "lse" and not tensor.is_contiguous():
            raise GrammarError(f"{name} must be contiguous")
        if tensor.data_ptr() % alignment:
            raise GrammarError(f"{name} must be {alignment}-byte aligned")


class MlaPrefillLibrary:
    # All ctypes handles for one retained DSO share its native configure table.
    _launch_locks = {}

    def __init__(self, build_directory, *, mutation=False, p0_buffers=False,
                 p0_wrong_pass=False, require_retained=False, retained_manifest_sha256=None):
        # Runtime gate: the kernel is compiled for a specific device, so it is
        # only run where that device is present.
        if torch.cuda.get_device_capability() != (12,1):
            raise RuntimeError('requires SM121')
        self.build = MlaPrefillBuild(build_directory, mutation=mutation,
                                     p0_buffers=p0_buffers, p0_wrong_pass=p0_wrong_pass,
                                     require_retained=require_retained,
                                     retained_manifest_sha256=retained_manifest_sha256)
        self.source = self.build.source
        self.source_sha256 = self.build.source_sha256
        self.flags = self.build.flags
        self.build_id = self.build.build_id
        self.path = self.build.path
        self.build_manifest = self.build.manifest
        self.handle = ctypes.CDLL(str(self.build.library_path))
        self.handle.tessera_mla_prefill_identity.argtypes=[ctypes.POINTER(Identity)]
        self.handle.tessera_mla_prefill_identity.restype=ctypes.c_int
        identity=Identity();self.handle.tessera_mla_prefill_identity(ctypes.byref(identity))
        self.identity={name:getattr(identity,name) for name,_ in Identity._fields_}
        expected={'abi':1,'cudacc_major':13,'cudacc_minor':0,'cudacc_build':88,'declared_fast_math':1,
                  'block_threads':384,'heads':32,'tile_entries':64,'model':3,'groups':2}
        if any(self.identity[k]!=v for k,v in expected.items()):raise RuntimeError(self.identity)
        self.launch=self.handle.tessera_mla_prefill_launch
        self.launch.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_float]*2+[ctypes.c_int]*3+[
                             ctypes.c_ulonglong]*3+[ctypes.c_void_p]
        self.launch.restype=ctypes.c_int

    def call(self,variant,q,kv,indices,out,lse):
        _require_launch_layout(variant, q, kv, indices, out, lse)
        require_kernel_buffers(dict(q=q, kv=kv, indices=indices), out=out, lse=lse)
        lock = self._launch_locks.setdefault((q.device, variant), threading.Lock())
        with torch.cuda.device(q.device), lock:
            rc = self.launch(variant, q.data_ptr(), kv.data_ptr(), indices.data_ptr(), out.data_ptr(),
                             lse.data_ptr(), 1.0/16.0, 1.0, q.shape[0], indices.shape[1], kv.shape[1],
                             kv.shape[1]*kv.shape[2], lse.stride(0), kv.shape[2],
                             torch.cuda.current_stream(q.device).cuda_stream)
        if rc:
            raise RuntimeError(f'kernel variant{variant} refused/failed rc{rc}')
