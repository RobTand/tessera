"""The host n-gram table and the safetensors header reader it stands on (tessera#2567).

NumPy only, no torch: the torch lane runs it, and the ``.bytes`` lane, which omits NumPy,
collects 0 tests.  Every checkpoint here is written by hand into ``tmp_path``: a header, then a
payload, split over three files, one of them mixed (other tensors before and after its shards).
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import textwrap

import pytest

np = pytest.importorskip("numpy")

from child_env import child_env  # noqa: E402
from tessera import checkpoint_files  # noqa: E402
from tessera.checkpoint_files import tensor_header, tensor_names  # noqa: E402
from tessera.errors import GrammarError  # noqa: E402
from tessera.metal_ngram import NgramTable, table_from_checkpoint  # noqa: E402

ROWS, DIM, SHARDS = 7, 8, 5
LAYOUT = (("model-00001.safetensors", (0, 1)), ("model-00002.safetensors", (2, 3)), ("model-00003.safetensors", (4,)))


def _shard_name(i):
    return f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"


def _write(path, tensors, metadata=None):
    """A safetensors file from ``[(name, dtype, shape, payload bytes)]``, in that order."""
    header, offset = {}, 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, dtype, shape, payload in tensors:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(payload)]}
        offset += len(payload)
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(t[3] for t in tensors))


def _bf16(rng, rows=ROWS, dim=DIM):
    return rng.integers(0, 1 << 16, (rows, dim), dtype=np.uint16)


@pytest.fixture
def checkpoint(tmp_path):
    """``(directory, [(tensor, file)], oracle uint16 [35, 8])``; file 2 also holds a F32 tensor before and a BF16 one after its shards."""
    rng = np.random.default_rng(7)
    arrays = [_bf16(rng) for _ in range(SHARDS)]
    for file, members in LAYOUT:
        tensors = [(_shard_name(i), "BF16", arrays[i].shape, arrays[i].tobytes()) for i in members]
        if file == LAYOUT[1][0]:
            tensors.insert(0, ("model.norm.weight", "F32", (3, 5), np.arange(15, dtype=np.float32).tobytes()))
            tensors.insert(2, ("model.tail.weight", "BF16", (2, 3), _bf16(rng, 2, 3).tobytes()))
        _write(tmp_path / file, tensors, metadata={"format": "pt"})
    pairs = [(_shard_name(i), file) for file, members in LAYOUT for i in members]
    return tmp_path, pairs, np.concatenate(arrays)


def _table(checkpoint, **kw):
    directory, pairs, _ = checkpoint
    return table_from_checkpoint(directory, pairs, expected_dim=DIM, **kw)


# ---------------------------------------------------------------------------
# the one header reader
# ---------------------------------------------------------------------------


def test_the_header_reader_gives_the_payload_start_and_tensor_names_are_its_keys(tmp_path):
    payload = np.arange(6, dtype=np.uint16).tobytes()
    _write(tmp_path / "a.safetensors", [("x", "BF16", (2, 3), payload), ("y", "BF16", (1, 3), payload[:6])], metadata={"format": "pt"})
    start, header = tensor_header(tmp_path / "a.safetensors")
    assert set(header) == {"__metadata__", "x", "y"} and header["x"]["data_offsets"] == [0, 12]
    raw = (tmp_path / "a.safetensors").read_bytes()
    assert start == 8 + struct.unpack("<Q", raw[:8])[0]
    assert raw[start + header["y"]["data_offsets"][0]:start + header["y"]["data_offsets"][1]] == payload[:6]
    assert tensor_names(tmp_path / "a.safetensors") == {"x", "y"} == set(header) - {"__metadata__"}


def test_tensor_names_reads_through_the_header_reader(tmp_path, monkeypatch):
    _write(tmp_path / "a.safetensors", [("x", "BF16", (1, 1), b"\0\0")])
    monkeypatch.setattr(checkpoint_files, "tensor_header", lambda path: (8, {"seen": {}, "__metadata__": {}}))
    assert tensor_names(tmp_path / "a.safetensors") == {"seen"}


def _file(tmp_path, content):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(content)
    return path


@pytest.mark.parametrize("content, match", [
    (b"", "truncated"), (b"\x01\x02\x03", "truncated"),
    (struct.pack("<Q", 99) + b"{}", "invalid safetensors header length"),
    (struct.pack("<Q", 3) + b"{{{", "Expecting"),
    (struct.pack("<Q", 2) + b"[]", "not an object"),
    (struct.pack("<Q", 4) + b"null", "not an object"),
    (struct.pack("<Q", 24) + b'{"a": {}, "a": {"b": 1}}', "duplicate JSON object key"),
])
def test_a_malformed_header_is_refused_by_both_readers(tmp_path, content, match):
    path = _file(tmp_path, content)
    for read in (tensor_header, tensor_names):
        with pytest.raises(ValueError, match=match):
            read(path)


# ---------------------------------------------------------------------------
# gather
# ---------------------------------------------------------------------------


def test_the_table_reads_the_checkpoints_shards_in_order_whatever_else_a_file_holds(checkpoint):
    with _table(checkpoint) as table:
        assert (table.rows, table.dim, table.num_shards, table.shard_rows) == (ROWS * SHARDS, DIM, SHARDS, ROWS)
        assert table.files == tuple(checkpoint[0] / file for file, _ in LAYOUT)
        assert np.array_equal(table.gather(np.arange(table.rows)), checkpoint[2])


@pytest.mark.parametrize("rows", [
    [0], [34], [3, 3, 3], [20, 1, 33, 1, 7, 6, 0, 14, 28], list(range(35))[::-1],
    [[0, 34], [7, 6], [13, 14]], [[[5, 5], [29, 2]], [[8, 21], [0, 34]]]], ids=str)
@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint8, np.uint64])
def test_gather_is_the_direct_index_of_the_checkpoint(checkpoint, rows, dtype):
    rows = np.asarray(rows, dtype)
    with _table(checkpoint) as table:
        got = table.gather(rows)
    assert got.dtype == np.uint16 and got.flags.c_contiguous and got.shape == (*rows.shape, DIM)
    assert np.array_equal(got, checkpoint[2][rows.astype(np.int64)])


def test_gather_takes_a_scalar_and_an_empty_array(checkpoint):
    with _table(checkpoint) as table:
        assert np.array_equal(table.gather(np.int64(9)), checkpoint[2][9])
        for shape in ((0,), (2, 0), (0, 3)):
            got = table.gather(np.empty(shape, np.int64))
            assert got.shape == (*shape, DIM) and got.dtype == np.uint16


def test_gather_reads_each_touched_shard_once_in_ascending_order(checkpoint):
    with _table(checkpoint) as table:
        reads = []

        class Spy:
            def __init__(self, view, index):
                self.view, self.index = view, index

            def __getitem__(self, local):
                reads.append((self.index, local.tolist()))
                return self.view[local]

        table._views[:] = [Spy(view, s) for s, view in enumerate(table._views)]
        table.gather(np.array([30, 8, 8, 1, 29, 0]))
    assert reads == [(0, [0, 1]), (1, [1]), (4, [1, 2])]


def test_the_table_is_closed_once_and_a_result_outlives_it(checkpoint):
    table = _table(checkpoint)
    kept = table.gather(np.array([0, 20, 34]))
    table.close()
    table.close()
    assert np.array_equal(kept, checkpoint[2][[0, 20, 34]])
    with pytest.raises(GrammarError, match="global_rows: the table is closed"):
        table.gather(np.array([0]))
    with _table(checkpoint) as again:
        pass
    with pytest.raises(GrammarError, match="closed"):
        again.gather(np.array([0]))


@pytest.mark.parametrize("rows, match", [
    (np.array([-1]), "global_rows: every row must be in 0..34"),
    (np.array([0, 35]), "global_rows: every row must be in 0..34"),
    (np.array([[0], [1 << 40]]), "global_rows"),
    (np.array([1 << 63], np.uint64), "global_rows"),
    (np.array([True, False]), "global_rows: expected an integer"),
    (np.array([0.0]), "global_rows: expected an integer"),
    ([0.5, 1], "global_rows: expected an integer"),
    (np.array(["1"]), "global_rows: expected an integer"),
])
def test_gather_refuses_a_bad_row_by_name_before_it_reads(checkpoint, rows, match):
    with _table(checkpoint) as table:
        table._views[:] = [None] * SHARDS
        with pytest.raises(GrammarError, match=match):
            table.gather(rows)


# ---------------------------------------------------------------------------
# what the table refuses at write of the table
# ---------------------------------------------------------------------------


def test_each_header_is_read_once_per_file(checkpoint):
    seen = []

    def counting(path):
        seen.append(path.name)
        return tensor_header(path)

    _table(checkpoint, header=counting).close()
    assert sorted(seen) == sorted(file for file, _ in LAYOUT)


def _mutated(checkpoint, tensor, **changes):
    """A header reader that reports ``tensor`` with ``changes`` applied to its entry."""
    def read(path):
        base, header = tensor_header(path)
        if tensor in header:
            header[tensor] = {**header[tensor], **changes}
        return base, header
    return read


@pytest.mark.parametrize("changes, match", [
    (dict(dtype="F16"), "dtype 'F16' is not BF16"),
    (dict(dtype=None), "dtype None is not BF16"),
    (dict(shape=[ROWS * DIM]), "is not .r, dim. with r, dim > 0"),
    (dict(shape=[ROWS, DIM, 1]), "is not .r, dim. with r, dim > 0"),
    (dict(shape=[0, DIM]), "is not .r, dim. with r, dim > 0"),
    (dict(shape=[ROWS, -DIM]), "is not .r, dim. with r, dim > 0"),
    (dict(shape=[ROWS, DIM * 2]), "dim 16 is not 8"),
    (dict(shape=[ROWS * 2, DIM]), "do not hold a BF16"),
    (dict(data_offsets=[0, 1]), "do not hold a BF16"),
    (dict(data_offsets=[-2, ROWS * DIM * 2 - 2]), "do not hold a BF16"),
    (dict(data_offsets=[40, 8]), "do not hold a BF16"),
    (dict(data_offsets=[0]), "is not .lo, hi."),
    (dict(data_offsets="0:1"), "is not .lo, hi."),
])
def test_a_shard_that_is_not_a_bf16_r_by_dim_tensor_is_refused_by_name(checkpoint, changes, match):
    name = _shard_name(3)
    with pytest.raises(GrammarError, match=f"{name}: .*{match}"):
        _table(checkpoint, header=_mutated(checkpoint, name, **changes))


def test_a_missing_tensor_and_a_mismatched_roster_are_refused(checkpoint):
    directory, pairs, _ = checkpoint
    with pytest.raises(GrammarError, match="absent.weight: not a tensor of model-00001.safetensors"):
        table_from_checkpoint(directory, [("absent.weight", pairs[0][1])], expected_dim=DIM)
    with pytest.raises(GrammarError, match="model.norm.weight: dtype 'F32' is not BF16"):
        table_from_checkpoint(directory, [("model.norm.weight", LAYOUT[1][0])], expected_dim=DIM)
    with pytest.raises(GrammarError, match="not a tensor of"):
        table_from_checkpoint(directory, [(pairs[0][0], LAYOUT[2][0])], expected_dim=DIM)
    with pytest.raises(GrammarError, match="at least one shard"):
        table_from_checkpoint(directory, [], expected_dim=DIM)
    with pytest.raises(GrammarError, match="each tensor named once"):
        table_from_checkpoint(directory, [pairs[0], pairs[0]], expected_dim=DIM)


def test_the_dim_is_required_and_checked_unless_explicitly_none(checkpoint):
    directory, pairs, _ = checkpoint
    with pytest.raises(TypeError, match="expected_dim"):
        table_from_checkpoint(directory, pairs)
    with pytest.raises(GrammarError, match=f"{pairs[0][0]}: dim {DIM} is not {DIM + 1}"):
        table_from_checkpoint(directory, pairs, expected_dim=DIM + 1)
    table_from_checkpoint(directory, pairs, expected_dim=None).close()


@pytest.mark.parametrize("bad_shard", ["../evil.safetensors", "sub/evil.safetensors", "..", ""])
def test_non_local_shard_filenames_are_refused(checkpoint, bad_shard):
    directory, pairs, _ = checkpoint
    with pytest.raises(ValueError, match="shard must be a local filename"):
        table_from_checkpoint(directory, [(pairs[0][0], bad_shard)], expected_dim=DIM)


def test_shards_that_disagree_in_rows_or_dim_are_refused(tmp_path):
    rng = np.random.default_rng(0)
    for rows, dim, match in ((ROWS - 1, DIM, "shard_1.weight: shape .6, 8. is not the table's .r, dim. .7, 8."),
                             (ROWS, DIM + 1, "shard_1.weight: shape .7, 9. is not the table's")):
        _write(tmp_path / "a.safetensors", [(_shard_name(0), "BF16", (ROWS, DIM), _bf16(rng).tobytes()),
                                            (_shard_name(1), "BF16", (rows, dim), _bf16(rng, rows, dim).tobytes())])
        with pytest.raises(GrammarError, match=match):
            table_from_checkpoint(tmp_path, [(_shard_name(0), "a.safetensors"), (_shard_name(1), "a.safetensors")], expected_dim=None)


def test_a_shard_whose_bytes_lie_outside_the_file_is_refused(checkpoint):
    directory, pairs, _ = checkpoint
    name, size = pairs[0][0], (directory / pairs[0][1]).stat().st_size

    def far(path):
        base, header = tensor_header(path)
        return base + size, header

    with pytest.raises(GrammarError, match=f"{name}: bytes .* lie outside model-00001.safetensors"):
        table_from_checkpoint(directory, pairs[:1], expected_dim=DIM, header=far)
    (directory / "truncated.safetensors").write_bytes((directory / pairs[0][1]).read_bytes()[:-1])
    with pytest.raises(GrammarError, match="lie outside truncated.safetensors"):
        table_from_checkpoint(directory, [(pairs[1][0], "truncated.safetensors")], expected_dim=DIM)


def test_an_empty_file_and_no_shards_are_refused(tmp_path):
    (tmp_path / "empty").write_bytes(b"")
    with pytest.raises(GrammarError, match="shard_0.weight: cannot map"):
        NgramTable([(_shard_name(0), tmp_path / "empty", 0, (1, 1))])
    with pytest.raises(GrammarError, match="at least one shard"):
        NgramTable([])


def test_a_refused_table_leaves_no_map_behind(checkpoint, monkeypatch):
    import mmap

    opened = []
    real = mmap.mmap

    def watched(*args, **kw):
        opened.append(real(*args, **kw))
        return opened[-1]

    monkeypatch.setattr(mmap, "mmap", watched)
    name = _shard_name(4)
    with pytest.raises(GrammarError):
        _table(checkpoint, header=_mutated(checkpoint, name, dtype="F16"))
    directory, pairs, _ = checkpoint
    path = directory / pairs[0][1]
    start = tensor_header(path)[0]
    for shards in ([(pairs[0][0], path, 10 ** 6, (ROWS, DIM))],
                   [(pairs[0][0], path, start, (ROWS, DIM)), (pairs[1][0], path, 10 ** 6, (ROWS, DIM))]):
        with pytest.raises(GrammarError, match="lie outside"):
            NgramTable(shards)
    assert len(opened) == 2 and all(mm.closed for mm in opened)


# ---------------------------------------------------------------------------
# lanes
# ---------------------------------------------------------------------------

CHILD = textwrap.dedent("""
    import importlib.abc, json, sys
    from pathlib import Path

    BLOCKED = ("mlx", "mlx_lm", "triton", "vllm", "torch", "safetensors")

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError("blocked: " + name)

    sys.meta_path.insert(0, Block())
    import numpy as np
    from tessera import metal_models, metal_ngram

    directory, name = Path(sys.argv[1]), sys.argv[2]
    with metal_ngram.table_from_checkpoint(directory, [(name, "a.safetensors")], expected_dim=None) as table:
        rows = table.gather(np.array([2, 0, 2])).tolist()
    plan = metal_models.plan_load({"modules": {}}, {"t": "f"}, lambda k: k, lambda k: None)
    print(json.dumps([rows, dict(plan.passthrough), sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)]))
""")


def test_the_table_and_the_plan_run_without_mlx_triton_vllm_or_torch(tmp_path):
    values = np.arange(12, dtype=np.uint16).reshape(3, 4)
    _write(tmp_path / "a.safetensors", [("t", "BF16", (3, 4), values.tobytes())])
    done = subprocess.run([sys.executable, "-c", CHILD, str(tmp_path), "t"], env=child_env(),
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    rows, passthrough, loaded = json.loads(done.stdout)
    assert rows == values[[2, 0, 2]].tolist() and passthrough == {"t": "f"} and loaded == []
