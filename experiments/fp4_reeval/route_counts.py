"""Verify live worker projection calls and GPU-side execution counters."""
import argparse
import json
import socket
from bisect import bisect_left
from pathlib import Path


def count_requests(requests, events, terms, routed_layers):
    ordered = sorted(events)
    times = [e[0] for e in ordered]
    counts = {}
    for req in requests:
        batch = ordered[bisect_left(times, req["start"]):bisect_left(times, req["end"])]
        if req["status"] != 200 or not batch:
            raise ValueError(f"missing successful request or worker calls: {req}")
        if any(t != terms or calls <= 0 for _, _, t, calls in batch):
            raise ValueError("unexpected terms or projection count")
        phase = "prefix_fill_or_prime"
        if req["scored"]:
            if (req["prompt"] - req["cached"] != 1 or len(batch) != routed_layers
                    or any(rows != 1 for _, rows, _, _ in batch)):
                raise ValueError(f"incomplete one-row decode evidence: {req}")
            phase = "scored_decode"
        record = counts.setdefault(phase, dict(layer_calls=0, projection_calls=0))
        record["layer_calls"] += len(batch)
        record["projection_calls"] += sum(e[3] for e in batch)
    return counts


def _diff_layer_counters(before, after, terms, routed_layers):
    if before.get("terms") != terms or after.get("terms") != terms:
        raise ValueError(f"unexpected terms in counter snapshots: before={before.get('terms')}, after={after.get('terms')}, expected={terms}")
    if before.get("activation") != "silu" or after.get("activation") != "silu":
        raise ValueError(f"unexpected activation in counter snapshots: {before.get('activation')!r} / {after.get('activation')!r}")
    b_layers = before.get("layers") or {}
    a_layers = after.get("layers") or {}
    if len(b_layers) != routed_layers or len(a_layers) != routed_layers or set(b_layers) != set(a_layers):
        raise ValueError(f"expected {routed_layers} matching routed layers, got {len(b_layers)} and {len(a_layers)}")
    deltas = {}
    for name in sorted(a_layers):
        bv = b_layers[name]
        av = a_layers[name]
        if len(bv) != 4 or len(av) != 4:
            raise ValueError(f"invalid counter tuple for layer {name}")
        delta = [av[i] - bv[i] for i in range(4)]
        if any(d < 0 for d in delta):
            raise ValueError(f"negative counter delta for layer {name}: {delta}")
        if delta[2] != delta[1] * terms:
            raise ValueError(f"executed GPU terms mismatch for layer {name}: active_tokens={delta[1]}, active_token_terms={delta[2]}, expected terms={terms}")
        deltas[name] = (delta, bv[3])
    unique = {tuple(d[:3]) for d, _ in deltas.values()}
    if len(unique) != 1:
        raise ValueError(f"routed layers disagreed on execution counts: {unique}")
    (calls, tokens, token_terms) = next(iter(unique))
    startup_padded = min(p for _, p in deltas.values())
    return calls, tokens, token_terms, startup_padded


def verify_gpu_counters(before, after, requests, terms, routed_layers):
    expected_tokens = 0
    scored_requests = 0
    for req in requests:
        if req["status"] != 200:
            raise ValueError(f"request failed with non-200 status: {req}")
        uncached = req["prompt"] - (req["cached"] or 0)
        if req["scored"]:
            if uncached != 1:
                raise ValueError(f"incomplete one-row decode evidence: {req}")
            scored_requests += 1
        expected_tokens += uncached
    calls, tokens, token_terms, startup_padded = _diff_layer_counters(before, after, terms, routed_layers)
    if calls < len(requests):
        raise ValueError(f"too few layer calls ({calls}) for {len(requests)} HTTP requests")
    if tokens != expected_tokens:
        raise ValueError(f"unexpected active tokens per layer: got {tokens}, expected {expected_tokens}")
    return {
        "routed_layers": routed_layers,
        "terms": terms,
        "requests": len(requests),
        "scored_requests": scored_requests,
        "layer_calls_per_layer": calls,
        "active_tokens_per_layer": tokens,
        "active_token_terms_per_layer": token_terms,
        "total_layer_calls": calls * routed_layers,
        "total_active_tokens": tokens * routed_layers,
        "total_active_token_terms": token_terms * routed_layers,
        "startup_padded_calls_per_layer": startup_padded,
    }


def verify_http_counters(before, after, terms, routed_layers, min_tokens=1):
    calls, tokens, token_terms, startup_padded = _diff_layer_counters(before, after, terms, routed_layers)
    if calls <= 0 or tokens < min_tokens:
        raise ValueError(f"insufficient HTTP execution counts: calls={calls}, active_tokens={tokens}, min_tokens={min_tokens}")
    return {
        "routed_layers": routed_layers,
        "terms": terms,
        "layer_calls_per_layer": calls,
        "active_tokens_per_layer": tokens,
        "active_token_terms_per_layer": token_terms,
        "total_layer_calls": calls * routed_layers,
        "total_active_tokens": tokens * routed_layers,
        "total_active_token_terms": token_terms * routed_layers,
        "startup_padded_calls_per_layer": startup_padded,
    }


def snapshot_counters(sock_path, out_path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(30.0)
        sock.connect(str(sock_path))
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    payload = b"".join(chunks)
    parsed = json.loads(payload)
    Path(out_path).write_text(json.dumps(parsed, indent=2) + "\n")
    return parsed


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "snapshot":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("sock", type=Path)
        p.add_argument("out", type=Path)
        a = p.parse_args()
        snapshot_counters(a.sock, a.out)
    elif len(sys.argv) >= 2 and sys.argv[1] == "verify-kl":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("arm", type=Path)
        p.add_argument("model", type=Path)
        p.add_argument("terms", type=int, choices=[1, 2])
        a = p.parse_args()
        cfg = json.loads((a.model / "config.json").read_bytes())
        summary = verify_gpu_counters(
            json.loads((a.arm / "counters-after-startup.json").read_text()),
            json.loads((a.arm / "counters-after-kl.json").read_text()),
            lines(a.arm / "kl-requests.jsonl"),
            a.terms,
            cfg["num_hidden_layers"] - cfg["num_dense_layers"],
        )
        print(json.dumps(summary, indent=2))
    elif len(sys.argv) >= 2 and sys.argv[1] == "verify-http":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("arm", type=Path)
        p.add_argument("model", type=Path)
        p.add_argument("terms", type=int, choices=[1, 2])
        p.add_argument("--min-tokens", type=int, default=1)
        a = p.parse_args()
        cfg = json.loads((a.model / "config.json").read_bytes())
        summary = verify_http_counters(
            json.loads((a.arm / "counters-after-kl.json").read_text()),
            json.loads((a.arm / "counters-after-http.json").read_text()),
            a.terms,
            cfg["num_hidden_layers"] - cfg["num_dense_layers"],
            min_tokens=a.min_tokens,
        )
        print(json.dumps(summary, indent=2))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("arm", type=Path)
        parser.add_argument("model", type=Path)
        parser.add_argument("terms", type=int, choices=[1, 2])
        args = parser.parse_args()
        config = json.loads((args.model / "config.json").read_bytes())
        counts = count_requests(lines(args.arm / "kl-requests.jsonl"), lines(args.arm / "routes.jsonl"),
                                args.terms, config["num_hidden_layers"] - config["num_dense_layers"])
        print(json.dumps(counts, indent=2))
