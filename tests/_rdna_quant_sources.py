"""Pin the sources of the RDNA FP8 T2 quantizer."""
import hashlib
from pathlib import Path


def assert_rdna_quant_source_digests():
    root = Path(__file__).resolve().parents[1]
    for path, digest in (
        ("src/tessera/serving/csrc/rdna_quant.cu",
         "ceae0267242126e7e2ddf3d44046bbfefe0706cdedaeb4c5a31798e2fabafab2"),
        ("src/tessera/serving/csrc/rdna_quant.cuh",
         "97bcdefb9ae352d1605ca1b368725031ba72c6a4afa485279f4db555a5e21206"),
        ("src/tessera/serving/csrc/rdna_wmma.cuh",
         "e32c0b69f3203d27b533d190d293370cce3571587ebf46cbf5b1ad66d5947201"),
    ):
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
