import math

import pytest
import torch

from tessera.multi_term_nvfp4 import quantize_nvfp4_multi_term


def test_decode_kl_and_weight_identity():
    from experiments.fp4_reeval.eval_nvfp4_kl import score, weight_digest

    teacher = torch.tensor([[.75, .25]], dtype=torch.float64).log()
    target = torch.tensor([1])
    assert score(teacher, teacher, target)[0].item() == 0
    kl, agreement, nll = score(teacher, torch.tensor([[.4, .6]], dtype=torch.float64).log(), target)
    assert kl.item() == pytest.approx(.75 * math.log(.75 / .4) + .25 * math.log(.25 / .6))
    assert agreement.item() == 0
    assert nll.item() == pytest.approx(-math.log(.6))
    planes = (torch.tensor([[1]], dtype=torch.uint8), torch.tensor([[2]], dtype=torch.uint8), torch.tensor([1.]))
    assert weight_digest(planes) == weight_digest(tuple(x.clone() for x in planes))
    for index in range(3):
        changed = list(planes)
        changed[index] = changed[index] + 1
        assert weight_digest(changed) != weight_digest(planes)


@pytest.mark.parametrize("terms,limit", [(2, 8), (3, 4)])
def test_chunked_expert_rows(terms, limit):
    from experiments.fp4_reeval.eval_nvfp4_kl import expert_batches

    rows = torch.arange(19 * 64).reshape(19, 64).float()
    encoded = []
    sizes = []
    for batch, route in expert_batches(rows, f"T{terms}-chunked-prefill"):
        assert route == f"T{terms}"
        sizes.append(len(batch))
        encoded.append(quantize_nvfp4_multi_term(batch.contiguous(), terms))
    assert sizes == [limit] * (len(rows) // limit) + [len(rows) % limit]
    actual = [torch.cat(parts, dim=1) for parts in zip(*encoded)]
    assert all(torch.equal(a, b) for a, b in zip(actual, quantize_nvfp4_multi_term(rows, terms)))
