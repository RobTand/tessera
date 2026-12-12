#!/usr/bin/env python3
"""The merge gate's base-relative policies, kept from the hosted gate (#1589).

Per-test budgets and the shrink-only slow list may not grow against the base,
and quarantine grows only in a change of its own, with an open owner issue for
every entry (tools/ci/gate_select.py). Exit 0 pass, 1 policy failure, 75 no
verdict.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/ci'))
import gate_budget  # noqa: E402
import gate_select  # noqa: E402

BUDGET = 'tools/ci/gate_budget.json'


def budget_policy(root, base):
    """Refuse a budget table that grows, or stops enforcing, against `base`."""
    current = baseline = gate_budget._budget_limits(json.loads((root / BUDGET).read_text()))
    # Check the commit separately: an unavailable target is not a bootstrap.
    if subprocess.run(['git', 'cat-file', '-e', f'{base}^{{commit}}'], cwd=root, capture_output=True).returncode:
        raise RuntimeError('budget target commit is unavailable: ' + base)
    if subprocess.run(['git', 'ls-tree', base, '--', BUDGET], cwd=root, text=True,
                      capture_output=True, check=True).stdout.strip():
        baseline = gate_budget._budget_limits(json.loads(subprocess.run(
            ['git', 'show', f'{base}:{BUDGET}'], cwd=root, text=True, capture_output=True, check=True).stdout))
    if baseline.get('enforce', False) and not current.get('enforce', False):
        raise gate_budget.BudgetFailure('Enforced test budgets may not be disabled')
    if (current['seconds'] > baseline['seconds'] or
            not current['slow'].keys() <= baseline['slow'].keys() or
            any(limit > baseline['slow'][name] for name, limit in current['slow'].items())):
        raise gate_budget.BudgetFailure('Test budgets and the explicit slow list may not grow versus the target')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    args = parser.parse_args(argv)
    try:
        budget_policy(ROOT, args.base)
        entries = gate_select.exclusion_entries(json.loads((ROOT / gate_select.QUARANTINE_PATH).read_text()))
        unknown = {row['target'].split('::', 1)[0] for row in entries} - set(gate_select.population(ROOT))
        if unknown:
            raise ValueError('quarantine files outside the test population: ' + ', '.join(sorted(unknown)))
        baseline = gate_select.base_quarantine(ROOT, args.base)
        changed = subprocess.run(['git', 'diff', '--name-only', '--no-renames', '-z', args.base, 'HEAD'], cwd=ROOT,
                                 capture_output=True, check=True).stdout.decode('utf-8', 'surrogateescape').split('\0')[:-1]
        gate_select.quarantine_policy(entries, gate_select.exclusion_entries(baseline)
                                      if baseline is not None else None, changed, root=ROOT)
        retries = ROOT / 'tools/ci/gate_flaky.json'
        marks = json.loads(retries.read_text()) if retries.exists() else {}
        if not isinstance(marks, dict):
            raise ValueError('retry marks must map exact nodes to owners')
        gate_select.check_quarantine_owners([*entries, *marks.values()])
    except ValueError as error:
        print('GATE_POLICY_FAILURE: ' + str(error), file=sys.stderr)
        return 1
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print('NO_VERDICT: ' + str(error), file=sys.stderr)
        return 75
    print('GATE_POLICY_PASS: budgets, quarantine and retry owners')
    return 0


if __name__ == '__main__':
    sys.exit(main())
