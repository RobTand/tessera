"""Reproduce the column score precision change in #2952."""

import torch

from tessera import encoder_identity as ei, linear_encoding


def square_columns_in_fp32(monkeypatch):
    """Round only the products. Keep the real FP64 sum and rate selection."""
    score = linear_encoding.column_importance_tensor
    square = torch.Tensor.square

    def regressed(weight, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "square", lambda x: square(x.float()).to(x.dtype))
            return score(weight, **kwargs)

    monkeypatch.setattr(linear_encoding, "column_importance_tensor", regressed)
    monkeypatch.setattr(ei, "_MEMO", [])
