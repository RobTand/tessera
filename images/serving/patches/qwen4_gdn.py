"""Match the four GDN constituent names at the parameter separator in pinned vLLM."""
from importlib.metadata import distribution
from pathlib import Path

target = Path(distribution("vllm").locate_file("vllm/model_executor/models/qwen3_5.py"))
source = target.read_text()
for member, owner in (("qkv", "qkvz"), ("z", "qkvz"), ("b", "ba"), ("a", "ba")):
    key = f'".in_proj_{member}": (".in_proj_{owner}",'
    if source.count(key) != 1:
        raise ValueError(f"Expected one Qwen3.5 GDN mapping for {key}")
    source = source.replace(key, f'".in_proj_{member}.": (".in_proj_{owner}.",')
target.write_text(source)
