# Issue 1351: GB10 measurement scope

## Open decision

The external execution and network owner is still unknown. The work requires executor and network configuration outside the writable Tessera checkout. The issue names neither the owner nor the configuration path.

Issue 1351 reports the following unverified results:
- The configured GPU action returned `URLError [Errno 101] Network is unreachable` for both fleet-configured Netdata endpoints (operation `a6d47d79c6e147ccd9ef033f497fcd7344044276e4b6488c6d26cf1ba29d5f0e`).
- The action interface offered no separate placement arms for the two boxes.

To resolve the decision, confirm the owner and location of the executor and network configuration. Recover the original selected-lane workload specification. The issue does not confirm the workload identity, inputs, or run parameters. Show that an admitted measurement execution path for that workload can reach the fleet Netdata endpoints. Show separate placements for the workload and identify the host for each GB10.

## Remaining acceptance work

- Selected-lane before/after measurements: pending.
- Controlled limiter experiment: pending.

This record does not establish hardware behavior. Source inspection and CPU tests cannot establish the required GPU, serving, or hardware evidence.

The current lead owns assignment, review, and admission. Keep issue 1351 open for the lead to handle PR #1498. Retired Issuegraph, TL2, and Paperclip instructions do not authorize legacy execution or a GPU run. Route all agent tests and GPU work through PrismaBuild. This work did not start a GPU run.
