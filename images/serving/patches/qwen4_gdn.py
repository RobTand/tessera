"""Patch GDN name mapping and initialize standard CUDA attention output."""
from importlib.metadata import distribution
from pathlib import Path

vllm = Path(distribution("vllm").locate_file("vllm"))
mapper = vllm / "model_executor/models/qwen3_5.py"
attention = vllm / "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
source = mapper.read_text()
for member, owner in (("qkv", "qkvz"), ("z", "qkvz"), ("b", "ba"), ("a", "ba")):
    key = f'".in_proj_{member}": (".in_proj_{owner}",'
    if source.count(key) != 1:
        raise ValueError(f"Expected one Qwen3.5 GDN mapping for {key}")
    source = source.replace(key, f'".in_proj_{member}.": (".in_proj_{owner}.",')

old = (
    "        # Uninitialized like the other attention backends: _forward_core\n"
    "        # writes every row up to num_actual_tokens. Padding rows behind it\n"
    "        # are only read by row-wise ops and never reach sampled outputs.\n"
    "        core_attn_out = torch.empty("
)
attention_source = attention.read_text()
if attention_source.count(old) != 1:
    raise ValueError("Expected one standard CUDA GDN attention allocation")

mapper.write_text(source)
attention.write_text(attention_source.replace(old, old.replace("torch.empty", "torch.zeros")))
