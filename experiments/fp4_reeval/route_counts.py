"""Join completed HTTP request intervals to live worker projection calls."""
import argparse
import json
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


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("terms", type=int, choices=[1, 2])
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_bytes())
    counts = count_requests(lines(args.arm / "kl-requests.jsonl"), lines(args.arm / "routes.jsonl"),
                            args.terms, config["num_hidden_layers"] - config["num_dense_layers"])
    print(json.dumps(counts, indent=2))
