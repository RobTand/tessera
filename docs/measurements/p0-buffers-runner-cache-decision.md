# P0 buffers: GPU runner/cache decision

## Decision

Use only an already verified retained `p0_buffers` selection.
Do not rebuild or retag banks.
Do not compile replacements or rewrite manifests.
This issue authorizes no GPU run.

Retired Issuegraph, TL2 and Paperclip dispatch instructions in the archive are historical. Keep the technical requirements and evidence; the current lead owns assignment, review and admission. They do not authorize a new legacy workflow or a GPU run.

Route all agent tests and GPU work through PrismaBuild; original direct-serving or legacy-runner exceptions are historical, not current authorization.

## Evidence

The [P0 packet](../../experiments/mla_prefill/P0_BUFFERS_PACKET.md#L143-L150) records historical retained builds in image `5be13705` with nvcc 13.0.88 for SM121a.
The packet records bounded operator and vLLM runtime qualification, not full-model serving qualification.
The packet excludes pre-correction artifacts from qualification.
[`MlaPrefillBuild`](../../src/tessera/serving/mla_prefill.py#L80) owns build selection and toolchain resolution, not the external runner/cache configuration.
Source inspection and CPU tests cannot establish GPU, serving or hardware evidence.
Historical TrustLadder provenance: `run:a0b16708aed94982a979de08d54c092d`, `run:a7411923340845f4aac48a65dba3c91d`, and `run:e6a774c808654c1b91696867f34dd50f`.
These runs do not prove current cache access.

## Remaining acceptance scope

The current runner/cache configuration owner remains open for confirmation.
The live external configuration filename remains unknown.
The identity and availability of matching retained artifacts remain open.

The TrustLadder GPU computation-arm executor/image/cache maintainer must supply the actual action image digest and the cache backing, mount and artifact-publication identities before configuration.
All four values remain open.
Then the maintainer must configure the existing repository `computation_arms.gpu` or global `computation.arms.gpu` runner/cache mechanism to expose the verified retained selection.
The selection must match the current source, toolchain and input identities.
The available evidence does not confirm such a match.

Return to the coordinator for #1314 disposition before another runtime campaign.
