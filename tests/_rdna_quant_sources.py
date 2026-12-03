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
         "e32c0b69f3203d27b533d190d293370cce3571587ebf46cbf5b1ad66d5947201"),
    ):
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
