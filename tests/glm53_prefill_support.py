"""Shared fixtures for glm53 prefill tests."""
from __future__ import annotations
import contextlib
import threading
from types import SimpleNamespace as NS
import torch


class TwoRanks:
    """Barrier-backed collectives for two threads, summing in rank order."""

    def __init__(self):
        self.barrier = threading.Barrier(2)
        self.slots = [None, None]
        self.local = threading.local()
        self.calls = {"all_reduce": 0, "all_gather": 0, "reduce_scatter": 0}

    @property
    def rank(self):
        return self.local.rank

    def _exchange(self, x):
        self.slots[self.rank] = x
        self.barrier.wait()
        a, b = self.slots
        self.barrier.wait()
        return a, b

    def all_reduce(self, x):
        if self.rank == 0:
            self.calls["all_reduce"] += 1
        a, b = self._exchange(x)
        return a + b

    def sp_all_gather(self, x):
        if self.rank == 0:
            self.calls["all_gather"] += 1
        a, b = self._exchange(x)
        return torch.cat([a, b], 0)

    def sp_reduce_scatter(self, x):
        if self.rank == 0:
            self.calls["reduce_scatter"] += 1
        pad = (-x.shape[0]) % 2
        if pad:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        a, b = self._exchange(x)
        s = a + b
        chunk = s.shape[0] // 2
        return s[self.rank * chunk:(self.rank + 1) * chunk]

    def sp_shard(self, x):
        pad = (-x.shape[0]) % 2
        if pad:
            x = torch.nn.functional.pad(x, (0, 0) * (x.ndim - 1) + (0, pad))
        chunk = x.shape[0] // 2
        return x[self.rank * chunk:(self.rank + 1) * chunk]

    def max_across_tp(self, v):
        a, b = self._exchange(v)
        return max(a, b)
H, N = 8, 4


def _hc_expand(x, n):
    return x.unsqueeze(1).expand(-1, n, -1).contiguous()


def _hc_contract(x, n):
    return torch.stack([row.sum(0) / n for row in x])


def _token_linear(x, weight):
    return torch.stack([torch.mv(weight, token) for token in x])


def _token_relu_linear(x, weight):
    return torch.stack([torch.relu(torch.mv(weight, token)) for token in x])


class RowParallel(torch.nn.Module):
    """Rank-sharded input columns; reduces inside when ``reduce_results``."""

    def __init__(self, full, ranks):
        super().__init__()
        self.full, self.ranks, self.reduce_results = full, ranks, True

    def forward(self, x_full_cols):
        r = self.ranks.rank
        k = self.full.shape[1] // 2
        part = _token_linear(x_full_cols[:, r * k:(r + 1) * k], self.full[:, r * k:(r + 1) * k])
        return self.ranks.all_reduce(part) if self.reduce_results else part


class Attn(torch.nn.Module):
    def __init__(self, w_in, w_out, ranks):
        super().__init__()
        self.w_in = w_in
        self.o_proj = RowParallel(w_out, ranks)

    def forward(self, hidden_states, positions):
        h = torch.stack([
            torch.tanh(torch.mv(self.w_in, token) + pos.double() * 1e-3)
            for token, pos in zip(hidden_states, positions, strict=True)
        ])
        return self.o_proj(h)


class MoeRunner:
    def __init__(self, w_up, w_down, ranks):
        self.moe_config = NS(skip_final_all_reduce=False, is_sequence_parallel=False,
                             moe_parallel_config=NS(use_all2all_kernels=False))
        self._fused_output_is_reduced = False
        self.zero_expert_type = None
        self.down = RowParallel(w_down, ranks)
        self.w_up = w_up

    def __call__(self, x):
        self.down.reduce_results = not self.moe_config.skip_final_all_reduce
        return self.down(_token_relu_linear(x, self.w_up))


class Moe(torch.nn.Module):
    def __init__(self, runner):
        super().__init__()
        self.experts = runner

    def forward(self, x):
        return self.experts(x)


class Dense(torch.nn.Module):
    def __init__(self, w_up, w_down, ranks):
        super().__init__()
        self.w_up = w_up
        self.down_proj = RowParallel(w_down, ranks)

    def forward(self, x):
        return self.down_proj(_token_relu_linear(x, self.w_up))


class Layer(torch.nn.Module):
    """The attributes and hc methods the rebound forward reads, per token."""

    def __init__(self, idx, n_layers, ranks, moe, gen):
        super().__init__()
        rnd = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64) * 0.3  # noqa: E731
        self.layer_idx, self.num_hidden_layers, self.n, self.hidden_size = idx, n_layers, N, H
        self.mhc, self.is_mtp_layer = True, False
        self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base = rnd(N, N * H), rnd(3), rnd(N)
        self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base = rnd(N, N * H), rnd(3), rnd(N)
        self.input_layernorm = NS(weight=NS(data=1 + rnd(H)), variance_epsilon=1e-6)
        self.post_attention_layernorm = NS(weight=NS(data=1 + rnd(H)), variance_epsilon=1e-6)
        self.self_attn = Attn(rnd(2 * H, H), rnd(H, 2 * H), ranks)
        if moe:
            self.mlp = Moe(MoeRunner(rnd(2 * H, H), rnd(H, 2 * H), ranks))
        else:
            self.mlp = Dense(rnd(2 * H, H), rnd(H, 2 * H), ranks)
        self._mlp_is_moe = moe

    @staticmethod
    def _pre_token(residual, fn, scale, base, norm_weight, norm_eps):
        projected = torch.mv(fn, residual.reshape(-1))
        mix = torch.sigmoid(projected * scale[0] + base)
        comb = torch.softmax(mix.unsqueeze(-1) * mix.unsqueeze(-2), -1)  # (N, N)
        x = (mix.unsqueeze(-1) * residual).sum(0)
        x = x * torch.rsqrt(x.pow(2).mean() + norm_eps) * norm_weight
        return mix.unsqueeze(-1), comb, x

    def _pre(self, residual, fn, scale, base, norm_weight=None, norm_eps=0.0):
        # SP changes T; run every floating-point op on one token so dispatch and
        # reduction order cannot vary across stock, sharded, or single-token calls.
        items = [self._pre_token(row, fn, scale, base, norm_weight, norm_eps) for row in residual]
        return tuple(torch.stack(group) for group in zip(*items, strict=True))

    hc_pre = _pre

    def hc_post(self, x, residual, post, comb):
        return torch.stack([
            torch.mm(c, r) + p * x_i.unsqueeze(0)
            for x_i, r, p, c in zip(x, residual, post, comb, strict=True)
        ])

    def hc_fused_post_pre(self, x, residual, post, comb, fn, scale, base, norm_weight=None,
                          norm_eps=0.0):
        res = self.hc_post(x, residual, post, comb)
        post2, comb2, x2 = self._pre(res, fn, scale, base, norm_weight, norm_eps)
        return res, post2, comb2, x2


def stock_forward(self, positions, hidden_states, residual=None, post=None, comb=None):
    """The stock non-SP mHC forward: reductions happen inside the modules."""
    x = hidden_states
    if post is None:
        if self.layer_idx == 0:
            x = _hc_expand(x, self.n)
        residual = x
        post, comb, x = self.hc_pre(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
                                    norm_weight=self.input_layernorm.weight.data,
                                    norm_eps=self.input_layernorm.variance_epsilon)
    else:
        residual, post, comb, x = self.hc_fused_post_pre(
            x, residual, post, comb, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
            norm_weight=self.input_layernorm.weight.data,
            norm_eps=self.input_layernorm.variance_epsilon)
    x = self.self_attn(hidden_states=x, positions=positions)
    residual, post, comb, x = self.hc_fused_post_pre(
        x, residual, post, comb, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base,
        norm_weight=self.post_attention_layernorm.weight.data,
        norm_eps=self.post_attention_layernorm.variance_epsilon)
    x = self.mlp(x)
    if self.layer_idx == self.num_hidden_layers - 1:
        x = self.hc_post(x, residual, post, comb)
        return _hc_contract(x, self.n), None, None, None
    return x, residual, post, comb


def _stack(ranks, seed=0):
    gen = torch.Generator().manual_seed(seed)
    kinds = [False, True, True]  # a dense layer, then MoE layers
    return [Layer(i, len(kinds), ranks, moe, gen) for i, moe in enumerate(kinds)]


def _run(ranks, forward, t, passes=1, stacks=None):
    """Both ranks through the stack ``passes`` times; each rank's output of the last pass.

    ``forward`` is one callable for both ranks or a per-rank pair (each rank
    process holds its own SP state).
    """
    gen = torch.Generator().manual_seed(7)
    hidden = torch.randn(t, H, generator=gen, dtype=torch.float64)
    positions = torch.arange(t)
    out, errors = [None, None], []
    forwards = forward if isinstance(forward, (list, tuple)) else (forward, forward)

    def worker(rank, layers):
        ranks.local.rank = rank
        try:
            for _ in range(passes):
                x, res, post, comb = hidden.clone(), None, None, None
                for layer in layers:
                    x, res, post, comb = forwards[rank](layer, positions, x, res, post, comb)
            out[rank] = x
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
            ranks.barrier.abort()

    # Each rank owns its own module objects (the reduce flags are per rank).
    stacks = stacks or [_stack(ranks), _stack(ranks)]
    threads = [threading.Thread(target=worker, args=(r, stacks[r])) for r in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=60)
    if errors:
        raise errors[0]
    return out, stacks


def _ops(ranks, exact=lambda t, hidden, n: True):
    """The forward's ops on the two-rank stand-in.  ``full_split`` records, per rank,
    the token count it forces while it is open (``ranks.local.forced``)."""

    @contextlib.contextmanager
    def full_split(tokens):
        previous = getattr(ranks.local, "forced", None)
        ranks.local.forced = tokens
        try:
            yield
        finally:
            ranks.local.forced = previous

    return NS(sp_shard=ranks.sp_shard, sp_all_gather=ranks.sp_all_gather,
              sp_reduce_scatter=ranks.sp_reduce_scatter, all_reduce=ranks.all_reduce,
              hc_expand=_hc_expand, hc_contract=_hc_contract, max_across_tp=ranks.max_across_tp,
              sp_exact=exact, sp_available=lambda: True, full_split=full_split)


class _NoCuda:
    class cuda:  # noqa: N801
        @staticmethod
        def is_current_stream_capturing():
            return False
