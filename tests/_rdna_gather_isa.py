"""ISA audit of the vocabulary gather kernels, used by the three register-direct checks."""
import re

STORE = {16: r"(?:b128|dwordx4)", 8: r"(?:b64|dwordx2)"}


def gather_failures(text, target, windows, store_bytes):
    """Failures for `gather_rows_kernel`: one Wave32 kernel per window in `windows` (None for an
    unparameterised kernel), no spills, scratch or static LDS, and the vector output store."""
    fields = {}
    for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
        name = re.search(r"(?m)^    \.name:\s+(\S+)", record)
        if name:
            fields[name[1]] = [int(re.search(rf"(?m)^    \.{key}:\s+(\d+)", record)[1])
                               for key in ("sgpr_spill_count", "vgpr_spill_count", "vgpr_count", "wavefront_size")]
    failures, seen = [], set()
    for match in re.finditer(r"\.amdhsa_kernel (\w*18gather_rows_kernel(?:ILi(\d+)E)?\w*)\n(.*?)\.end_amdhsa_kernel",
                             text, re.S):
        name, window, metadata = match[1], match[2] and int(match[2]), match[3]
        seen.add(window)
        private, lds = (int(re.search(rf"\.amdhsa_{key} (\d+)", metadata)[1])
                        for key in ("private_segment_fixed_size", "group_segment_fixed_size"))
        sgpr_spills, vgpr_spills, vgprs, wave = fields[name]
        print(f"gather_rows_kernel {target} L={window} VGPRs={vgprs} LDS={lds} private={private} "
              f"SGPR_spills={sgpr_spills} VGPR_spills={vgpr_spills} wave={wave}", flush=True)
        if private or lds or sgpr_spills or vgpr_spills or wave != 32:
            failures.append(f"{name}: private={private}, LDS={lds}, SGPR_spills={sgpr_spills}, "
                            f"VGPR_spills={vgpr_spills}, wave={wave}")
        body = text[text.rindex(name + ":", 0, match.start()):match.start()]
        vec_stores = re.findall(rf"(?:global|flat)_store_{STORE[store_bytes]}\b", body)
        need_stores = 2 if store_bytes == 16 else 1
        if len(vec_stores) < need_stores:
            failures.append(f"{name}: expected at least {need_stores} {8 * store_bytes}-bit global output store(s), "
                            f"found {len(vec_stores)}")
        if re.search(
            r"\b(?:global|flat|buffer)_store_(?:(?:short|byte|b16|b8)(?:_d16_hi)?|d16_hi_(?:short|byte|b16|b8))\b",
            body,
        ):
            failures.append(f"{name}: scalar 8/16-bit global store in gather kernel")
        if re.search(r"\bv_wmma_|\bds_(?:load|read|store|write)", body):
            failures.append(f"{name}: WMMA or LDS access in a gather kernel")
    if seen != set(windows):
        failures.append(f"gather_rows_kernel windows {sorted(seen, key=str)}, expected {sorted(windows, key=str)}")
    return failures
