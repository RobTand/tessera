"""Shared fixtures for routed window classes cuda tests."""
import dataclasses
import torch
from tessera import routed_fused as rf
from tessera.native_window_moe import PackedWindowMoeBundles, WindowUnitAxis
from tessera.serving.native_ops import require_native_fp8_quant
from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa
from routed_fused_window_support import _sched
from window_gemm_grouped_support import Expert
HIDDEN, INTER, EXPERTS = 256, 128, 8


def _profiles(three=False):
    # Down may use a distinct schedule, while gate and up share one.
    return ([(0, 2, 512, 768), (2, 5, 768, 896), (5, 8, 1024, 1024)] if three else
            [(0, 4, 768, 896), (4, 8, 1024, 1024)])


def _packed(family, *, three=False, profiles=None, device="cuda"):
    if family == "e4m3" and device == "cuda":
        require_native_fp8_quant("routed E4M3 class fixture")
    profiles = _profiles(three) if profiles is None else profiles
    experts = profiles[-1][1]
    qs = [(g, d) for start, end, g, d in profiles for _ in range(start, end)]
    stacks = []
    for role, rows, cols in ((0, INTER, HIDDEN), (1, INTER, HIDDEN), (2, HIDDEN, INTER)):
        stack = []
        for e, (gate, down) in enumerate(qs):
            init = (torch.arange(cols, dtype=torch.int32) + e) if e % 2 else None
            ex = Expert(rows, cols, _sched(cols, down if role == 2 else gate),
                        5200 + 100 * role + e, family=family, init=init, device=device)
            stack.append(dataclasses.replace(ex.unit,
                initial_state=None if init is None else init.to(device)))
        stacks.append(stack)
    axis = WindowUnitAxis(experts, ("gate", "up", "down"), family=family,
        word_runs={role: [(unit.rep.words.numel(), unit.rep.runs.shape[0]) for unit in stack]
                   for role, stack in zip(("gate", "up", "down"), stacks)})
    for role, stack in zip(("gate", "up", "down"), stacks):
        for e, unit in enumerate(stack):
            axis.put(role, e, unit)
    soa = axis.finish()
    def bundle(role):
        s = soa[role]
        return prepare_grouped_window_gemm_from_soa(
            words_all=s["words"], table_all=s["table"], codes_all=s["codes"], native_all=s["native"],
            scale_all=s["scale"], runs_all=s["runs"], init_all=s["init"], has_init=s["has_init"],
            word_off=s["word_off"], tile_words=s["tile_words"], total_words=s["total_words"],
            run_off=s["run_off"], perm_all=s["perm"], rows=s["rows"], cols=s["cols"],
            experts=experts, window_bits=s["window_bits"], family=family, block_m=32, block_n=64,
            block_k=64)
    return PackedWindowMoeBundles(*(bundle(role) for role in ("gate", "up", "down")), family=family,
        expert_classes=[{"start": start, "end": end, "q256": {"w13": [g, g], "w2": [d]}}
                        for start, end, g, d in profiles])


def _packed_indexed_multiclass(family, *, device="cuda"):
    """Two classes (2 and 3 experts): gate AB|ACA, up AB|CAC, down DD|DDD (U_stack=4 > E_class)."""
    packed = _packed(family, profiles=[(0, 2, 768, 896), (2, 5, 1024, 1024)], device=device)
    shifts = (0, 3, 7, 11)
    if family == "value":
        pool = [torch.roll(packed.gate.table_all[0], s) for s in shifts]
        assert len({t.detach().cpu().view(torch.uint8).numpy().tobytes() for t in pool}) == 4
        assign = lambda b, pat: dataclasses.replace(b, table_all=torch.stack([pool[i] for i in pat]).contiguous())
    else:
        pool = [torch.roll(packed.gate.codes_all[0], s) for s in shifts]
        native = packed.gate.native_all[:1].expand(5, -1).contiguous()
        assert len({native[0][t.long()].detach().cpu().numpy().tobytes() for t in pool}) == 4
        assign = lambda b, pat: dataclasses.replace(
            b, codes_all=torch.stack([pool[i] for i in pat]).contiguous(), native_all=native.clone())
    return dataclasses.replace(
        packed,
        gate=assign(packed.gate, (0, 1, 0, 2, 0)),
        up=assign(packed.up, (0, 1, 2, 0, 2)),
        down=assign(packed.down, (3, 3, 3, 3, 3)),
    )


def _pure_launch(adapter, mode, x, scale, routing, out, *, weight):
    """The previous pure-stack entry, not the class dispatcher or its counter code."""
    cls = adapter.classes[0]
    down = mode == 2
    b0, b1 = (cls.down, cls.down) if down else (cls.gate, cls.up)
    w0, w1 = (cls.words_down, cls.words_down) if down else (cls.words_gate, cls.words_up)
    t0, t1 = (cls.table_down, cls.table_down) if down else (cls.table_gate, cls.table_up)
    i0, i1 = (cls.table_idx_down, None) if down else (cls.table_idx_gate, cls.table_idx_up)
    r0, r1 = (cls.runs_down, cls.runs_down) if down else (cls.runs_gate, cls.runs_up)
    d0, d1 = (cls.bdesc_down, cls.bdesc_down) if down else (cls.bdesc_gate, cls.bdesc_up)
    bm = rf.superblock_rows(adapter.library, mode, routing.tokens)
    counter = torch.zeros(1, dtype=torch.int32, device=x.device)
    empty = torch.empty(0, dtype=torch.float32, device=x.device)
    rf._ext(adapter.library).routed_fused_forward(
        mode, adapter.fp8, x, scale if scale is not None else empty,
        w0, w1, t0, t1, b0.init_all, b1.init_all, b0.has_init, b1.has_init,
        b0.scale_all, b1.scale_all, r0, r1, d0, d1,
        cls.tile_words_down if down else cls.tile_words_gate_up,
        cls.slot_words_down if down else cls.slot_words_gate_up, adapter.piece_major,
        routing.offsets, routing.flat_sorted, routing.rw_sorted, routing.superblocks(bm), counter,
        routing.top_k, 1 if down else 0, weight, 2.0,
        out, torch.cuda.get_device_properties(x.device).multi_processor_count, bm, **rf._table_indices(mode, i0, i1))
