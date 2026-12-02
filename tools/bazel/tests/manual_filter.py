"""Check mixed test selection on a BuildBuddy runner. Pass Bazel flags after the script name."""
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/ci'))
import bazel_gate


def main(flags):
    with tempfile.TemporaryDirectory(prefix='manual_filter_', dir=ROOT) as temporary:
        package = Path(temporary)
        (package / 'ok.py').write_text('pass\n')
        rule = 'py_test(name="{}", srcs=["ok.py"], main="ok.py", tags={})\n'
        (package / 'BUILD.bazel').write_text('load("@rules_python//python:defs.bzl", "py_test")\n'
                                             + rule.format('selected', []) + rule.format('manual', ['manual']))
        selected, manual = [f'//{package.name}:{name}' for name in ('selected', 'manual')]
        workspace = bazel_gate.Workspace(ROOT)
        statuses, _ = workspace.test([selected, manual], 'remote', {}, str(package / 'probe'),
                                     extra=flags, build_targets=[manual])
        bep = package / 'probe-bep.json'
        events = map(json.loads, bep.read_text().splitlines())
        built = {bazel_gate.canonical_label(event['id']['targetCompleted']['label']) for event in events
                 if 'targetCompleted' in event['id'] and event['completed'].get('success')}
        assert workspace.last_test_exit == 0 and statuses.get(selected) == 'PASSED', statuses
        assert manual in built, 'the combined invocation did not build the manual test'
        assert manual not in statuses, 'the combined invocation executed the manual test'
        print('Manual target built. Only the selected test ran.')


if __name__ == '__main__':
    main(sys.argv[1:])
