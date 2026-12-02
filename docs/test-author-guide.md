# Test author guide

See [Deterministic test authoring](../AGENTS.md#deterministic-test-authoring)
for the repository rules.

## Control timing

Wait for an event or a condition that shows readiness. Do not use sleeps to
wait for readiness. Use a generous timeout only to stop a failed wait.
Inject a clock to test time limits. Advance that clock in the test. Do not
use elapsed host time as a pass condition.

## Isolate test inputs

Use `tmp_path` for files. Do not use fixed paths. Do not assume that a new
file gets a new inode number. Do not assume that a write changes the file's
modification time. Seed random number generators. Use a fake network transport.
Do not make network calls. Do not depend on host load, CPU count, scheduling
order, or test order.

## Set resource limits

Fit the declared CPU and memory limits in ordinary and `pytest-xdist` runs.
Set worker and native thread counts for those limits.

## Prove the repair

Control the test inputs to cause the failure on each run before the fix.
Test one fault at a time. Check the cause of the rejection when you expect
a rejection. Record the assertion that fails on the old code. Check that
the same assertion passes after the fix. Do not retry, quarantine, skip,
or weaken a test to fix a flake.
