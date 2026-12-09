"""The per-test budget rules that the hosted gate and the Bazel runner share.

This module names no gate table, so the Bazel runner that imports it carries
no table as data: a budget change reruns only the test whose --budget slice
changed (#2862).
"""
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from gate_junit import test_name

BUDGET_ENFORCEMENT_TOLERANCE = 1.5


class BudgetFailure(ValueError):
    """A definite policy failure, never an infrastructure retry."""


def _budget_limits(config):
    if not isinstance(config, dict) or not isinstance(config.get('slow'), dict):
        raise BudgetFailure('Test budget requires seconds and a slow map')
    limits = [config.get('seconds'), *config['slow'].values()]
    if (any(isinstance(limit, bool) or not isinstance(limit, (int, float)) or
            not math.isfinite(limit) or limit <= 0 for limit in limits) or
            any(not isinstance(name, str) or not name for name in config['slow'])):
        raise BudgetFailure('Test budget limits must be finite positive seconds')
    return config


def _budget_timings(junit, files, config, require_all=True):
    observed, seconds = set(), {}
    for case in ET.parse(junit).iter('testcase'):
        filename, name = case.get('file', '').removeprefix('./'), case.get('name', '')
        name = test_name(name)
        classname = case.get('classname', '')
        if not classname and case.find('skipped') is not None and (name in files or filename in files):
            continue  # A module-level importorskip is not a test timing.
        if filename not in files or not name:
            raise ValueError('JUnit timing has missing or unexpected test identity')
        module = filename.removesuffix('.py').replace('/', '.')
        if classname != module and not classname.startswith(module + '.'):
            raise ValueError('JUnit timing cannot resolve test class: ' + classname)
        classes = classname[len(module):].lstrip('.').replace('.', '::')
        nodeid = filename + '::' + (classes + '::' if classes else '') + name
        try:
            elapsed = float(case.attrib['time'])
        except (KeyError, ValueError) as error:
            raise ValueError('JUnit timing missing or invalid for ' + nodeid) from error
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('JUnit timing must be finite nonnegative seconds: ' + nodeid)
        observed.add(filename)
        seconds[nodeid] = seconds.get(nodeid, 0) + elapsed
    if require_all and observed != set(files):
        raise ValueError('JUnit timings do not cover every assigned file')
    return [{'nodeid': nodeid, 'seconds': elapsed,
             'budget_seconds': config['slow'].get(nodeid, config['seconds'])}
            for nodeid, elapsed in sorted(seconds.items())
            if elapsed > config['slow'].get(nodeid, config['seconds'])]


def _write_budget_warnings(junit, warnings):
    messages = [
        f"BUDGET_WARNING: {row['nodeid']}: {row['seconds']:.3f}s > "
        f"{row['budget_seconds']:.3f}s policy"
        for row in warnings]
    text = '\n'.join(messages)
    print(text)
    tree = ET.parse(junit)
    suite = next(tree.iter('testsuite'), tree.getroot())
    output = suite.find('system-out')
    if output is None:
        output = ET.SubElement(suite, 'system-out')
    output.text = (output.text + '\n' if output.text else '') + text
    staged = junit.with_suffix('.warnings.xml')
    tree.write(staged, encoding='utf-8', xml_declaration=True)
    staged.replace(junit)
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with Path(summary).open('a') as handle:
            handle.write('\n## Per-test budget warnings\n\n' +
                         f'{len(messages)} warnings; complete list in junit.xml and result.json.\n\n' +
                         '\n'.join('- ' + message[:1000] for message in messages[:25]) + '\n' +
                         (f'{len(messages) - 25} more warnings in junit.xml.\n' if len(messages) > 25 else ''))
