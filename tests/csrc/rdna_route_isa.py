"""Audit the route kernels that every RDNA register-direct binding compiles from rdna_regdirect_common.cuh."""
import re

ROUTE_KERNELS = ("17route_pack_kernel", "22topk_route_pack_kernel", "18topk_select_kernel")


def route_kernel_failures(text):
    """Each route kernel appears once, runs Wave32, and uses no static LDS, private bytes or spills."""
    records = {}
    for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
        fields = dict(re.findall(r"(?m)^    \.(\w+):\s+(\S+)", record))
        if "name" in fields:
            records[fields["name"]] = fields
    failures = []
    for marker in ROUTE_KERNELS:
        names = [name for name in records if marker in name]
        if len(names) != 1:
            failures.append(f"expected one {marker[2:]}, found {names}")
            continue
        fields = records[names[0]]
        resources = [int(fields[f]) for f in ("group_segment_fixed_size", "private_segment_fixed_size",
                                              "sgpr_spill_count", "vgpr_spill_count")]
        if resources != [0] * 4 or fields["wavefront_size"] != "32":
            failures.append(f"{marker[2:]}: static LDS, private bytes, SGPR and VGPR spills={resources}, "
                            f"wave={fields['wavefront_size']}")
        print(f"route {marker[2:]} VGPRs={fields['vgpr_count']} SGPRs={fields['sgpr_count']} "
              f"static_LDS={resources[0]} private={resources[1]} spills={resources[2]},{resources[3]} "
              f"wave={fields['wavefront_size']}", flush=True)
    return failures
