"""Measure live HTTP token times and integrate NVML power over each batch."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from time import monotonic
from urllib.request import Request, urlopen


def energy_joules(samples, start, end):
    if not samples or not samples[0][0] <= start < end <= samples[-1][0]:
        raise ValueError("power samples must cover the request interval")
    energy = 0
    for (t, p), (u, q) in zip(samples, samples[1:]):
        a, b = max(start, t), min(end, u)
        if a < b:
            slope = (q - p) / (u - t)
            energy += (b - a) * (p + slope * ((a + b) / 2 - t))
    return energy


def completion(prompt):
    body = dict(model="eval", prompt=prompt, stream=True, max_tokens=128,
                temperature=0, ignore_eos=True, return_token_ids=True)
    req = Request("http://127.0.0.1:8300/v1/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    start = monotonic()
    arrivals = []
    with urlopen(req, timeout=900) as response:
        for line in response:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                ids = json.loads(line[6:])["choices"][0]["token_ids"] or []
                if len(ids) > 1:
                    raise ValueError("stream chunk contains multiple tokens")
                if ids:
                    arrivals.append(monotonic())
    end = monotonic()
    if len(arrivals) != 128:
        raise ValueError(f"received {len(arrivals)} output tokens")
    return dict(start=start, end=end, arrivals=arrivals)


def measure(out, prompts, concurrency):
    import pynvml as nv

    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    samples = []
    stop = Event()
    def sample():
        samples.append((monotonic(), nv.nvmlDeviceGetPowerUsage(handle) / 1000))
    def monitor():
        while not stop.wait(.1):
            sample()
    with ThreadPoolExecutor(concurrency) as workers:
        list(workers.map(completion, prompts[:concurrency]))
        sample()
        thread = Thread(target=monitor)
        thread.start()
        try:
            rows = list(workers.map(completion, prompts[concurrency:2*concurrency]))
        finally:
            stop.set()
            thread.join()
            sample()
            nv.nvmlShutdown()
    start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
    energy = energy_joules(samples, start, end)
    tokens = sum(len(r["arrivals"]) for r in rows)
    summary = dict(tokens=tokens, tok_s=tokens/(end-start), watts=energy/(end-start),
                   tok_j=tokens/energy, ttft_ms=1000*mean(r["arrivals"][0]-r["start"] for r in rows),
                   itl_ms=1000*mean(b-a for r in rows for a,b in zip(r["arrivals"], r["arrivals"][1:])))
    (out / f"http-m{concurrency}.json").write_text(json.dumps(dict(summary=summary, requests=rows, power=samples)))


if __name__ == "__main__":
    import sys
    chunks = json.loads(Path(sys.argv[1]).read_text())["chunks"]
    for m in (1, 4):
        measure(Path(sys.argv[2]), [c[:128] for c in chunks], m)
