"""Pin the sources of the RDNA FP8 T2 quantizer."""
import hashlib
from pathlib import Path


def assert_rdna_quant_source_digests():
    root = Path(__file__).resolve().parents[1]
    for path, digest in (
        ("src/tessera/serving/csrc/rdna_quant.cu",
         "e1dbc70db4a4384499c10a3d2f1e3b3f26a1846277ac10c90799625b08106a54"),
        ("src/tessera/serving/csrc/rdna_quant.cuh",
         "97bcdefb9ae352d1605ca1b368725031ba72c6a4afa485279f4db555a5e21206"),
        ("src/tessera/serving/csrc/rdna_wmma.cuh",
         "61c658aa3a8e60e7844e28f0d3e1b40fe7050724f12a66351d4cd5b06b224464"),
    ):
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
