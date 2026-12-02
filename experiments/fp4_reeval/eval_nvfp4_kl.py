"""Teacher-forced LFM decode with independent KV caches and shared NVFP4 expert weights."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import torch
from torch import nn

from tessera.multi_term_nvfp4 import (
    dequantize_nvfp4_weight, nvfp4_multi_term_gemm, packed_terms, quantize_nvfp4_multi_term_cuda,
)

MODEL = Path("/mnt/shared/models/LFM2.5-8B-A1B-BF16")
CORPUS = Path("/mnt/shared/tessera-kl/corpus_n8_s512.json")
ARMS = ("BF16", "W4A16", "W4A8", "W4A8-2term", "Static W4A4", "T1", "T2", "T3")


CHUNK_LIMITS = {"T2-chunked-prefill": 8, "T3-chunked-prefill": 4}
HYBRID = "W4A8-prefill + T2-decode"
PREFILL_ARMS = ("BF16", "W4A16", "T2", *CHUNK_LIMITS, HYBRID)


def expert_batches(rows, arm):
    if arm in CHUNK_LIMITS:
        for batch in rows.split(CHUNK_LIMITS[arm]):
            yield batch, arm[:2]
    elif arm == HYBRID:
        yield rows, "T2" if packed_terms(2, len(rows)) == 2 else "W4A8"
    elif arm.startswith("T"):
        yield rows, f"T{packed_terms(int(arm[1:]), len(rows))}"
    else:
        yield rows, arm


def score(teacher, student, target):
    p = teacher.double().log_softmax(-1)
    q = student.double().log_softmax(-1)
    return ((p.exp() * (p - q)).sum(-1), p.argmax(-1) == q.argmax(-1),
            -q.gather(-1, target.reshape(-1, 1)).flatten())


def weight_digest(planes):
    h = hashlib.sha256()
    for plane in planes:
        h.update(plane.reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def stock(x, multiplier):
    from vllm import _custom_ops
    q, sf = _custom_ops.scaled_fp4_quant(x, multiplier.reshape(1), is_sf_swizzled_layout=False)
    return q, sf.view(torch.uint8), multiplier.reciprocal()


def fp8(x):
    scale = x.abs().amax(-1, keepdim=True) / 448
    return (x / scale.masked_fill(scale == 0, 1)).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale


class Experts(nn.Module):
    def __init__(self, original, manifest, counts):
        super().__init__()
        self.weights = []
        self.counts = counts
        self.static = torch.tensor(896., device="cuda")
        self.act = original.act_fn
        for gate_up, down in zip(original.gate_up_proj, original.down_proj, strict=True):
            expert = []
            for w in (gate_up, down):
                planes = stock(w, 2688 / w.float().abs().max())
                manifest.append(weight_digest(planes))
                expert.append((planes, dequantize_nvfp4_weight(planes, dtype=torch.float32)))
            self.weights.append(expert)

    def project(self, x, weight, route):
        planes, decoded = weight
        if route.startswith("T"):
            return nvfp4_multi_term_gemm(quantize_nvfp4_multi_term_cuda(x, int(route[1:])), planes)
        if route == "Static W4A4":
            q, sf, _ = stock(x, self.static)
            return nvfp4_multi_term_gemm((q[None], sf[None], self.static.expand(1, len(x)).contiguous()), planes)
        x = x.float()
        if route.startswith("W4A8"):
            first = fp8(x)
            x = first + fp8(x - first) if route.endswith("2term") else first
        return (x @ decoded.T).bfloat16()

    def forward(self, x, indices, weights):
        out = torch.zeros_like(x)
        for expert in indices.unique().tolist():
            slots, tokens = torch.where(indices.T == expert)
            gate_up, down = self.weights[expert]
            for batch, route in expert_batches(torch.stack((tokens, slots), dim=1), self.arm):
                token, slot = batch.unbind(1)
                used = int(route[1:]) if route.startswith("T") else 1
                self.counts[(self.phase, len(batch), used)] += 1
                gate, up = self.project(x[token], gate_up, route).chunk(2, -1)
                y = self.project(self.act(gate) * up, down, route)
                out.index_add_(0, token, (y * weights[token, slot, None]).to(out.dtype))
        return out


def summary(values):
    kl, agree, nll = torch.tensor(values, dtype=torch.float64).T
    median, p95, p99 = kl.quantile(torch.tensor([.5, .95, .99], dtype=kl.dtype)).tolist()
    return dict(n=len(kl), mean=kl.mean().item(), median=median, p95=p95, p99=p99,
                maximum=kl.max().item(), top1_percent=100*agree.mean().item(), ppl=math.exp(nll.mean().item()))


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluator-commit", required=False)
    parser.add_argument("--prefill-control", action="store_true")
    args = parser.parse_args()
    corpus = json.loads(CORPUS.read_bytes())
    source = Path(corpus["tokenizer"]["path"])
    for name, digest in corpus["tokenizer"]["files"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    src = AutoTokenizer.from_pretrained(source)
    dst = AutoTokenizer.from_pretrained(MODEL)
    seqs = []
    for chunk in corpus["chunks"]:
        text = src.decode(chunk, clean_up_tokenization_spaces=False)
        tokens = dst.encode(text, add_special_tokens=False)[:193]
        assert len(tokens) == 193
        seqs.append(tokens)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 attn_implementation="eager", experts_implementation="eager").cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest, replacements, teacher = [], [], {}
    counts = Counter()
    record = dict(model=str(MODEL), source_attestation=json.loads((MODEL/"tessera-source-attestation.json").read_text()),
                  corpus=str(CORPUS), corpus_sha256=hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
                  tokens=seqs, prefix=128, steps=64, device=torch.cuda.get_device_name(), torch=torch.__version__,
                  arms={})
    record.update(evaluator_commit=args.evaluator_commit, transformers=version("transformers"), vllm=version("vllm"))
    for arm in (PREFILL_ARMS if args.prefill_control else ARMS):
        if arm == "W4A16":
            for block in list(model.modules()):
                if type(block).__name__ == "Lfm2MoeSparseMoeBlock":
                    block.experts = Experts(block.experts, manifest, counts)
                    replacements.append(block.experts)
            assert len(replacements) == model.config.num_hidden_layers - model.config.num_dense_layers
            record["expert_plane_sha256"] = manifest
        for mod in replacements:
            mod.arm = arm
        counts.clear()
        positions = []
        for i, seq in enumerate(seqs):
            ids = torch.tensor(seq, device="cuda").unsqueeze(0)
            for mod in replacements:
                mod.phase = "prefill"
            cache = model(ids[:, :128], use_cache=True, logits_to_keep=1).past_key_values
            assert cache is not None
            for mod in replacements:
                mod.phase = "decode"
            rows = []
            for j in range(128, 192):
                result = model(ids[:, j:j+1], past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                logits = result.logits[:, -1]
                if arm == "BF16":
                    teacher[i, j] = logits.cpu()
                rows.append([v.item() for v in score(teacher[i, j].cuda(), logits, ids[:, j+1])])
            positions.append(rows)
            print(arm, i, flush=True)
        if arm == "BF16" and args.prefill_control:
            diagnostic = dict(bos_id=dst.bos_token_id, first_tokens=[seq[0] for seq in seqs])
            bos_losses, full_losses = [], []
            for i, seq in enumerate(seqs):
                ids = torch.tensor([seq], device="cuda")
                targets = ids[:, 129:].T
                with_bos = torch.cat((ids.new_tensor([[dst.bos_token_id]]), ids[:, :-1]), dim=1)
                logits = model(with_bos, use_cache=False, logits_to_keep=64).logits[0]
                bos_losses.extend((-logits.double().log_softmax(-1).gather(1, targets)).flatten().tolist())
                full = model(ids[:, :-1], use_cache=False, logits_to_keep=64).logits[0]
                full_losses.extend((-full.double().log_softmax(-1).gather(1, targets)).flatten().tolist())
                if i == 0:
                    cached = torch.cat([teacher[i, j] for j in range(128, 192)]).cuda()
                    kl, agreement, loss = score(full, cached, targets)
                    diagnostic.update(max_abs_logit_delta=(full.float()-cached.float()).abs().max().item(),
                                      mean_kl_full_to_cached=kl.mean().item(), top1_matches=agreement.sum().item(),
                                      cached_ppl=loss.mean().exp().item(),
                                      full_ppl=score(full, full, targets)[2].mean().exp().item())
            diagnostic["full_no_bos_ppl"] = math.exp(sum(full_losses) / len(full_losses))
            diagnostic["full_bos_ppl"] = math.exp(sum(bos_losses) / len(bos_losses))
            record["bf16_diagnostic"] = diagnostic
        stats = summary([row for prompt in positions for row in prompt])
        record["arms"][arm] = dict(aggregate=stats, prompts=list(map(summary, positions)), positions=positions,
                                   route_counts=[[*k, v] for k, v in sorted(counts.items())])
        if "W4A16" in record["arms"]:
            floor = record["arms"]["W4A16"]["aggregate"]["mean"]
            for result in record["arms"].values():
                result["aggregate"]["excess_vs_W4A16"] = result["aggregate"]["mean"] - floor
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
