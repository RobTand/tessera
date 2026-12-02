"""Compare GLM expert control outputs with their reference tensors."""


def error(got, expected):
    import torch
    g, e = got.float(), expected.float()
    delta = g - e
    return {'finite': bool(torch.isfinite(g).all() and torch.isfinite(e).all()),
            'max_abs': float(delta.abs().max()),
            'relative_l2': float(delta.norm() / e.norm().clamp_min(1e-20))}


def compare(got, expected):
    if got.numel() == expected.numel() == 0:
        assert got.shape == expected.shape and got.dtype == expected.dtype
        return {'finite':True,'max_abs':0.,'relative_l2':0.}
    return error(got,expected)
