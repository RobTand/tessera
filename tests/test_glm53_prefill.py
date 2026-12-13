"""CPU checks for ``tessera.serving.glm53_prefill``."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace as NS

import pytest
import torch

from tessera.serving import glm53_prefill as gp
from tessera.serving.flags import reset_for_tests


@pytest.fixture(autouse=True)
def _reset_prefill_flag_latches():
    reset_for_tests("TESSERA_GLM53_KDA_CONV_SPLIT")
    yield
    reset_for_tests("TESSERA_GLM53_KDA_CONV_SPLIT")


def _config(architectures=("Glm5NextForConditionalGeneration",)):
    return NS(model_config=NS(hf_config=NS(architectures=list(architectures))),
              compilation_config=NS(custom_ops=["none"]))


# ------------------------------------------------------------------ KDA conv per slice


def _ref_conv(x, weight, bias, activation="silu", conv_states=None, has_initial_state=None,
              cache_indices=None, query_start_loc=None, metadata=None):
    """vLLM's causal_conv1d_fn contract on CPU: x (dim, T) channel-last, varlen, conv_states
    (cache, dim, width-1) updated in place, output allocated with empty_like(x)."""
    assert x.stride(0) == 1 and x.stride(1) > 1, "channel-last only, like the kernel's wrapper"
    out = torch.empty_like(x)
    width = weight.shape[1]
    for b in range(query_start_loc.numel() - 1):
        s, e = int(query_start_loc[b]), int(query_start_loc[b + 1])
        ci = int(cache_indices[b])
        hist = conv_states[ci].clone() if bool(has_initial_state[b]) else \
            torch.zeros(x.shape[0], width - 1, dtype=x.dtype)
        xs = torch.cat([hist, x[:, s:e]], dim=1)
        for t in range(e - s):
            acc = torch.zeros(x.shape[0], dtype=torch.float32)
            for k in range(width):
                acc = acc + weight[:, k].float() * xs[:, t + k].float()
            if bias is not None:
                acc = acc + bias.float()
            out[:, s + t] = torch.nn.functional.silu(acc).to(x.dtype)
        conv_states[ci].copy_(xs[:, -(width - 1):])
    return out


def _conv_inputs(p=8, width=4, lens=(5, 2, 9), seed=0):
    g = torch.Generator().manual_seed(seed)
    t = sum(lens)
    qkv = torch.randn(t, 3 * p, generator=g).to(torch.bfloat16)
    weight = torch.randn(3 * p, width, generator=g).to(torch.bfloat16)
    states = torch.randn(4, 3 * p, width - 1, generator=g).to(torch.bfloat16)
    qsl = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32)
    has = torch.tensor([True, False, True][:len(lens)])
    idx = torch.tensor([2, 0, 3][:len(lens)], dtype=torch.int32)
    return qkv, weight, states, has, idx, qsl


def test_kda_conv_split_equals_the_merged_conv_and_is_dense():
    p = 8
    qkv, weight, states, has, idx, qsl = _conv_inputs(p=p, lens=(5, 2, 9))  # one sequence shorter than width
    s_stock, s_split = states.clone(), states.clone()
    merged = _ref_conv(qkv.transpose(0, 1), weight, None, conv_states=s_stock, has_initial_state=has,
                       cache_indices=idx, query_start_loc=qsl).transpose(0, 1)
    q0, k0, v0 = merged.split(p, dim=-1)
    q, k, v = gp.conv_split(_ref_conv, qkv, weight, None, s_split, has, idx, qsl, None, p)
    for a, b in ((q, q0), (k, k0), (v, v0)):
        assert torch.equal(a, b)
        assert a.is_contiguous()  # FlashKDA's .contiguous() is then a no-op
    assert not q0.is_contiguous()  # the stock split is row-strided: what FlashKDA copies
    assert torch.equal(s_split, s_stock)


def test_kda_conv_split_keeps_the_merged_call_with_a_bias():
    p = 8
    qkv, weight, states, has, idx, qsl = _conv_inputs(p=p)
    bias = torch.randn(3 * p).to(torch.bfloat16)
    calls = []

    def conv(x, *a, **kw):
        calls.append(tuple(x.shape))
        return _ref_conv(x, *a, **kw)

    q, k, v = gp.conv_split(conv, qkv, weight, bias, states, has, idx, qsl, None, p)
    assert calls == [(3 * p, qkv.shape[0])]
    assert not q.is_contiguous()


_KDA_SRC = '''
def eager_break_during_capture(fn):
    fn._decorated = True
    return fn


class Glm5NextLinearAttention:
    @eager_break_during_capture
    def _forward(self, qkv_ns, conv_weights, conv_bias, conv_state, has_initial_state,
                 non_spec_state_indices_tensor, non_spec_query_start_loc, attn_metadata_narrowed):
        if True:
%s
        return q_ns, k_ns, v_ns
'''


def _kda_module(tmp_path, body, name="kda_fake"):
    import importlib.util
    f = tmp_path / f"{name}.py"
    f.write_text(_KDA_SRC % body)
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.causal_conv1d_fn = _ref_conv
    return mod


def test_kda_recompiled_forward_takes_the_split_and_keeps_the_decorator(tmp_path):
    mod = _kda_module(tmp_path, gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"))
    stock = mod.Glm5NextLinearAttention._forward
    new, why = gp.recompile_kda_forward(mod)
    assert new is not None, why
    assert getattr(new, "_decorated", False) and new._tessera_kda_conv_split
    assert "_tessera_glm53_conv_split" in new.__code__.co_names
    assert "_tessera_glm53_conv_split" not in vars(mod)  # vLLM's namespace untouched
    p = 8
    qkv, weight, states, has, idx, qsl = _conv_inputs(p=p)
    self_ = NS(local_projection_size=p)
    s1, s2 = states.clone(), states.clone()
    want = stock(self_, qkv, weight, None, s1, has, idx, qsl, None)
    got = new(self_, qkv, weight, None, s2, has, idx, qsl, None)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert all(t.is_contiguous() for t in got) and torch.equal(s1, s2)


@pytest.mark.parametrize("body, needle", [
    ("            q_ns = k_ns = v_ns = None", "occurs 0 times"),
    (gp.KDA_STOCK_CONV_BLOCK.rstrip("\n") + "\n" + gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"), "occurs 2 times"),
])
def test_kda_recompile_declines_unless_the_block_occurs_once(tmp_path, body, needle):
    new, why = gp.recompile_kda_forward(_kda_module(tmp_path, body))
    assert new is None and needle in why


def test_kda_recompile_declines_on_other_decorators(tmp_path):
    mod = _kda_module(tmp_path, gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"))
    src = (tmp_path / "kda_fake.py").read_text().replace("    @eager_break_during_capture\n", "")
    (tmp_path / "kda_fake.py").write_text(src)
    new, why = gp.recompile_kda_forward(mod)
    assert new is None and "decorators" in why


def test_kda_recompile_compiles_exactly_the_edited_stock_method(tmp_path):
    """The served ``_forward`` is the stock method's own lines with the one block swapped,
    dedented and compiled under the override's file name, in a copy of the module's
    namespace.  This pins what runs, whichever module does the parse and the exec."""
    import ast
    import textwrap

    mod = _kda_module(tmp_path, gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"))
    new, why = gp.recompile_kda_forward(mod)
    assert new is not None, why
    src = (tmp_path / "kda_fake.py").read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == gp.KDA_CLASS)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == gp.KDA_METHOD)
    text = "".join(src.splitlines(keepends=True)[fn.lineno - 1:fn.end_lineno])
    text = textwrap.dedent(text.replace(gp.KDA_STOCK_CONV_BLOCK, gp.KDA_SPLIT_CONV_BLOCK))
    ns: dict = {}
    exec(compile(text, f"<tessera glm53_prefill: {gp.KDA_CLASS}.{gp.KDA_METHOD} conv split>", "exec"), ns)
    want, got = ns[gp.KDA_METHOD].__code__, new.__code__
    for attr in ("co_code", "co_consts", "co_names", "co_varnames", "co_filename", "co_firstlineno",
                 "co_argcount"):
        assert getattr(got, attr) == getattr(want, attr), attr
    assert set(new.__globals__) == set(vars(mod)) | {"_tessera_glm53_conv_split", gp.KDA_METHOD}
    assert new.__globals__["_tessera_glm53_conv_split"] is gp.conv_split


@pytest.fixture
def current_config(monkeypatch):
    import sys

    cfg = _config()
    vllm_config = NS(get_current_vllm_config_or_none=lambda: cfg)
    monkeypatch.setitem(sys.modules, "vllm", NS(config=vllm_config))
    return cfg


@pytest.mark.parametrize("value", ["1", "yes"])
def test_install_ignores_retired_onorm_flag(monkeypatch, current_config, value):
    monkeypatch.setenv("TESSERA_GLM53_ONORM_CUDA", value)
    gp.install_for_current_config()
    assert current_config.compilation_config.custom_ops == ["none"]
    for name in ("onorm_cuda_enabled", "enable_onorm_cuda", "ONORM_OP", "_ONORM_DONE"):
        assert not hasattr(gp, name), name


def test_serve_start_imports_and_install_order(monkeypatch, current_config):
    """KDA checks its module digests before the mHC fusion install."""
    import types

    from tessera.serving import mhc_fusion, stock_interface

    monkeypatch.setenv("TESSERA_GLM53_KDA_CONV_SPLIT", "on")
    monkeypatch.setattr(gp, "_INSTALLED", {})
    events = []

    def fake_import(name):
        events.append(("import", name))
        return types.ModuleType(name)  # no __file__, so no digest and no interface matches

    monkeypatch.setattr(stock_interface, "importlib", NS(import_module=fake_import))
    for module, fn_name in ((gp, "install_kda_conv_split"), (mhc_fusion, "install_mhc_fusion")):
        def wrapped(config, orig=getattr(module, fn_name), fn_name=fn_name):
            events.append(("install", fn_name))
            return orig(config)
        monkeypatch.setattr(module, fn_name, wrapped)

    gp.install_for_current_config()

    assert events == ([("install", "install_kda_conv_split")]
                      + [("import", n) for n in gp.KDA_MODULES]
                      + [("install", "install_mhc_fusion")])


def test_kda_install_off_by_default_and_declines_on_digest_mismatch(monkeypatch, tmp_path):
    monkeypatch.delenv("TESSERA_GLM53_KDA_CONV_SPLIT", raising=False)
    assert gp.kda_conv_split_mode() == "off" and gp.install_kda_conv_split(_config()) is False
    monkeypatch.setenv("TESSERA_GLM53_KDA_CONV_SPLIT", "sometimes")
    with pytest.raises(ValueError):
        gp.kda_conv_split_mode()
    # The enabled installation is a separate process-configuration scenario.
    reset_for_tests("TESSERA_GLM53_KDA_CONV_SPLIT")
    monkeypatch.setenv("TESSERA_GLM53_KDA_CONV_SPLIT", "on")
    mod = _kda_module(tmp_path, gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"))
    conv = NS(__name__=gp.KDA_MODULES[1], __file__=str(tmp_path / "kda_fake.py"))
    monkeypatch.setattr(gp, "import_modules", lambda names: ((mod, conv), ""))
    stock = mod.Glm5NextLinearAttention._forward
    assert gp._install_kda_conv_split(_config()) is False  # digests are not the inspected ones
    assert mod.Glm5NextLinearAttention._forward is stock
    digest = hashlib.sha256((tmp_path / "kda_fake.py").read_bytes()).hexdigest()
    monkeypatch.setattr(gp, "_KDA_INTERFACES", (gp._Interface("test", (digest, digest)),))
    assert gp._install_kda_conv_split(_config()) is True
    assert mod.Glm5NextLinearAttention._forward._tessera_kda_conv_split
    assert gp._install_kda_conv_split(_config()) is True  # idempotent
    assert gp._install_kda_conv_split(_config(architectures=["Other"])) is False


def test_kda_pinned_interface_names_every_module():
    for interface in gp._KDA_INTERFACES:
        assert len(interface.digests) == len(gp.KDA_MODULES)
        assert all(len(d) == 64 for d in interface.digests)


def test_install_decision_follows_config(monkeypatch):
    name, flag, mode = "install_kda_conv_split", "TESSERA_GLM53_KDA_CONV_SPLIT", "on"
    import weakref

    class Config(NS):
        pass

    calls = []

    def decide(config, *args):
        active = bool(config and config.active)
        calls.append(active)
        return active

    monkeypatch.setenv(flag, mode)
    monkeypatch.setattr(gp, "_INSTALLED", {})
    monkeypatch.setattr(gp, "id", lambda config: 1, raising=False)
    monkeypatch.setattr(gp, "_" + name, decide)
    install = getattr(gp, name)
    first = Config(active=True)
    ref = weakref.ref(first)
    assert install(first) and install(first)
    del first
    assert ref() is None
    second = NS(active=False)
    assert install(second) is False
    assert install(second) is False
    assert install(None) is False
    assert calls == [True, False, False]
