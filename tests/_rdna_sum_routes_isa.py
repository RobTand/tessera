"""ISA audit of the shared RDNA token-sum kernel, used by the three register-direct checks."""
import re

# Global memory instruction per lane width: V BF16 lanes move 16 * V bits.
WIDTH = {8: r"(?:b128|dwordx4)", 4: r"(?:b64|dwordx2)", 1: r"(?:u16|ushort|b16|short|d16\w*)"}
SCALAR_16 = r"(?:global|flat)_(?:load|store)_(?:u16|ushort|b16|short|d16\w*)\b"


def sum_routes_failures(text, target):
    """Failures for `sum_routes_kernel<V>` at V = 1, 4, 8: Wave32, no spills, scratch, static LDS or WMMA,
    and one vector load plus one vector store of the full lane width (no 16-bit access at V > 1)."""
    spills = {}
    for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
        name = re.search(r"(?m)^    \.name:\s+(\S+)", record)
        if name:
            spills[name[1]] = [
                int(re.search(rf"(?m)^    \.{reg}:\s+(\d+)", record)[1])
                for reg in ("sgpr_spill_count", "vgpr_spill_count", "vgpr_count", "sgpr_count", "wavefront_size")]
    failures, seen = [], set()
    for match in re.finditer(r"\.amdhsa_kernel (\w*sum_routes_kernelILi(\d+)E\w+)\n(.*?)\.end_amdhsa_kernel", text, re.S):
        name, width, metadata = match[1], int(match[2]), match[3]
        seen.add(width)
        private, lds = (int(re.search(rf"\.amdhsa_{field} (\d+)", metadata)[1])
                        for field in ("private_segment_fixed_size", "group_segment_fixed_size"))
        sgpr_spills, vgpr_spills, vgprs, sgprs, wave = spills[name]
        print(f"sum_routes_kernel {target} V={width} VGPRs={vgprs} SGPRs={sgprs} LDS={lds} private={private} "
              f"SGPR_spills={sgpr_spills} VGPR_spills={vgpr_spills} wave={wave}", flush=True)
        if private or lds or sgpr_spills or vgpr_spills or wave != 32:
            failures.append(f"{name}: private={private}, LDS={lds}, SGPR_spills={sgpr_spills}, "
                            f"VGPR_spills={vgpr_spills}, wave={wave}")
        body = text[text.rindex(name + ":", 0, match.start()):match.start()]
        for kind in ("load", "store"):
            if not re.search(rf"(?:global|flat)_{kind}_{WIDTH.get(width)}\b", body):
                failures.append(f"{name}: no {16 * width}-bit global {kind}")
        if "v_wmma_" in body:
            failures.append(f"{name}: WMMA in the token sum")
        if width > 1 and re.search(SCALAR_16, body):
            failures.append(f"{name}: 16-bit global access in a vector kernel")
    if seen != set(WIDTH):
        failures.append(f"sum_routes_kernel widths {sorted(seen)}, expected {sorted(WIDTH)}")
    return failures
