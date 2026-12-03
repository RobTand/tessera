"""Pin the sources of the RDNA FP8 T2 quantizer."""
import hashlib
from pathlib import Path


def assert_rdna_quant_source_digests():
    root = Path(__file__).resolve().parents[1]
    for path, digest in (
        ("src/tessera/serving/csrc/rdna_quant.cu",
         "7dbb54aebea9ff9a317428fff261626862a859980bc36bd3e9d8dddd70c9c8d2"),
        ("src/tessera/serving/csrc/rdna_quant.cuh",
         "100213a32444852ab2e58b8383cca75f9700bd2bb28cf9637dc8bdcf77c5c4a3"),
        ("src/tessera/serving/csrc/rdna_wmma.cuh",
         "2dacf71afd5daf38f762a722cff4b756bebffbdb23d7addc3981f8c756914b8a"),
    ):
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
