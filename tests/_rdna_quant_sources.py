"""Pin the sources of the RDNA FP8 T2 quantizer."""
import hashlib
from pathlib import Path


def assert_rdna_quant_source_digests():
    root = Path(__file__).resolve().parents[1]
    for path, digest in (
        ("src/tessera/serving/csrc/rdna_quant.cu",
         "ceae0267242126e7e2ddf3d44046bbfefe0706cdedaeb4c5a31798e2fabafab2"),
        ("src/tessera/serving/csrc/rdna_quant.cuh",
         "0c40e8381244d38090a025aadd8fcccb39bc8fe17aff149114044dad50b02d3b"),
        ("src/tessera/serving/csrc/rdna_wmma.cuh",
         "e32c0b69f3203d27b533d190d293370cce3571587ebf46cbf5b1ad66d5947201"),
    ):
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
