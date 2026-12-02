"""Record each HTTP interval so worker counters can be joined to scored requests."""
import json
import sys
from pathlib import Path
from time import monotonic

import requests


if __name__ == "__main__":
    tools, output, *args = sys.argv[1:]
    sys.path.insert(0, tools)
    import kl_tool

    post = requests.post
    with (Path(output) / "kl-requests.jsonl").open("w", buffering=1) as log:
        def timed_post(url, **kwargs):
            start = monotonic()
            response = post(url, **kwargs)
            end = monotonic()
            body = kwargs["json"]
            usage = response.json().get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            log.write(json.dumps(dict(start=start, end=end, scored="logprobs" in body,
                                      prompt=len(body["prompt"]), cached=details.get("cached_tokens"),
                                      status=response.status_code)) + "\n")
            return response
        requests.post = timed_post
        sys.exit(kl_tool.main(["dump", *args]))
