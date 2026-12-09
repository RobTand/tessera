"""Memoize identical CPU trellis solves; each call returns a fresh copy of the states."""


def _cpu_trellis_memo():
    import tessera.encode as encoder
    from tessera.export import stamped_fixture_id
    stamped_fixture_id()
    solve, solutions = encoder._viterbi_window_cpu, {}
    def solve_once(tuples, wrows, table, window_bits, rate, cols, chunk, want_sse=True, nonfinite=None):
        key = (tuple(None if t is None else (t.dtype, t.shape, t.stride(), t.numpy().tobytes())
                     for t in (tuples, wrows, table)), window_bits, rate, cols, chunk, want_sse)
        if key not in solutions:
            solutions[key] = solve(tuples, wrows, table, window_bits, rate, cols, chunk, want_sse, nonfinite)
        elif nonfinite is not None:
            nonfinite.logical_or_(solutions[key][0].lt(0).any())
        states, sse = solutions[key]
        return states.clone(), sse
    return encoder, "_viterbi_window_cpu", solve_once
