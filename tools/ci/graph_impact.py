"""Shared, stdlib-only graph-impact policy.

Input contract: ``tests: {test_id: set(source_file)}``, ``edges: set((from, to))``,
and optional ``loc: {source_file: lines}``. Adapters also supply exactly
``test_packages: {test_id: package}``, ``base_package_max_reach: {package: int}``,
and ``edge_diff: {added: {rule_to_rule: [(from, to)], rule_to_source: [...]},
removed: {rule_to_rule: [...], rule_to_source: [...]}}`` to compare/check. Names are opaque, including Bazel
labels and Rust crates. With loc, its keys also declare unreached source files;
without it, source nodes are edge endpoints minus test IDs, plus test reach.
Zero-line files count in U but contribute zero weight to LOC-weighted U.

``measure(tests, edges, loc=None, test_packages=None, data_only_reach=None)`` returns a JSON-serializable measurement.
``compare(base, head, baseline, changed_tests=(), allowlist=None)`` returns
failures. Package maxima permit inherited reach; only SCC and edge rules
fail. U/LOC U are reported and keep their minimum on explicit baseline writes.
Base/head are measurements, base may be None. Adapters identify
changed test bodies and may add numeric figures and ``edge_groups`` to a
measurement. Baselines store figures, tolerances, the reach budget, and frozen
edge-group exceptions, never a full graph. ``baseline_record`` accepts extra
figure tolerances for migrating an existing check. ``check`` reads caller-given
baseline/allowlist paths, always prints the summary, and returns an exit code.
Adapters own graph discovery, git, source classification, and external blame.
Adapters can pass ``non_production_sources`` to compare, check and summary.
An existing production caller in another package can promote a staged source.
Each existing test that gains the source must reach an entry caller through base imports or programs.
The sparse ``data_only_reach`` map lists source files each test holds only as data.
Baseline option ``test_to_test`` defaults to ``strict``. Transitional ``reach``
permits a new test edge within its importer's base package reach, while the
total ``test_to_test_count`` retains its minimum and permits growth of five.
Such accepted test edges do not also fail generic fanout/reach attribution;
other added edges, conftest restrictions and all SCC checks still apply.
``test_to_test_strict_at_count`` and ``test_to_test_strict_by`` trigger reminders,
never an automatic mode change. Callers may override the mode in compare/check.
``explain(test_id)`` may return bazel-diff explain's Mermaid output, which check
prints on failure. The built-in shortest path supports pre-Bazel bridges.

Exceptions use exact diagnostic keys: ``reach:<test>``, ``edge:<group>:<a> ->
<b>``, ``figure:<name>``, and ``scc:<comma-separated sorted members>``. Reasons
must be nonempty, and allowlist_errors rejects new entries or changed reasons.
graph_impact.sha256 pins this repository's copy. Update downstream copies explicitly when syncing.
"""
from __future__ import annotations

from collections import deque
from datetime import date
import json
import math
from pathlib import Path
import statistics
import sys

SCHEMA = 'graph-impact.v1'
DEFAULT_TOLERANCES = {'u_pct': 1.0, 'loc_u_pct': 1.0, 'scc_max': 0}
TEST_EDGE_GROUPS = frozenset({'test_to_test', 'test_to_test_imports'})


def test_to_test_edges(graph):
    """Union canonical and adapter edge groups without counting aliases twice."""
    return set().union(*(set(graph.get('edge_groups', {}).get(group, ())) for group in TEST_EDGE_GROUPS))


def policy_mode(baseline, override=None):
    mode = override if override is not None else baseline.get('test_to_test', 'strict')
    if mode not in {'strict', 'reach'}:
        raise ValueError('test_to_test must be strict or reach')
    return mode


def policy_reminders(live, baseline, *, today=None):
    """Remind at the count or calendar boundary; switching remains explicit."""
    if policy_mode(baseline) != 'reach':
        return []
    count = len(test_to_test_edges(live))
    target = baseline.get('test_to_test_strict_at_count')
    deadline = baseline.get('test_to_test_strict_by')
    reasons = []
    if target is not None and count <= target:
        reasons.append(f'count {count} <= {target}')
    if deadline and (today or date.today()) >= date.fromisoformat(deadline):
        reasons.append(f'deadline {deadline} reached')
    return ['Reminder: switch test_to_test to strict (' + '; '.join(reasons) + ')'] if reasons else []


def components(nodes, edges):
    """Iterative Tarjan SCCs; stable results, including isolated nodes."""
    adjacency = {node: set() for node in nodes}
    for source, target in edges:
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set())
    index, low, active, stack, result = {}, {}, set(), [], []
    counter = 0
    for start in sorted(adjacency):
        if start in index:
            continue
        work = [(start, iter(sorted(adjacency[start])))]
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        active.add(start)
        while work:
            node, children = work[-1]
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    active.add(child)
                    work.append((child, iter(sorted(adjacency[child]))))
                    break
                if child in active:
                    low[node] = min(low[node], index[child])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    component = []
                    while True:
                        member = stack.pop()
                        active.remove(member)
                        component.append(member)
                        if member == node:
                            break
                    result.append(sorted(component))
    return sorted(result)


def measure(tests, edges, loc=None, *, test_packages=None, base_package_max_reach=None, edge_diff=None,
            data_only_reach=None):
    """Compute reach, fanout, U, weighted U, SCCs and reach distribution."""
    reach = {test: sorted(set(files)) for test, files in sorted(tests.items())}
    edges = set(map(tuple, edges))
    nodes = {node for edge in edges for node in edge} | set(reach)
    reached = set().union(*map(set, reach.values())) if reach else set()
    sources = (set(loc) if loc is not None else nodes - reach.keys()) | reached
    weights = {source: loc.get(source, 0) if loc is not None else 1 for source in sorted(sources)}
    if any(not isinstance(n, (int, float)) or not math.isfinite(n) or n < 0 for n in weights.values()):
        raise ValueError('LOC must be finite nonnegative line counts')
    dependents = dict.fromkeys(sorted(sources), 0)
    for files in reach.values():
        for source in files:
            dependents[source] += 1
    count = len(reach)
    denominator = count * len(sources)
    total_loc = sum(weights.values())
    sccs = components(nodes | sources, edges)
    largest = max(sccs, key=lambda row: (len(row), row), default=[])
    sizes = sorted(map(len, reach.values()))
    return {'reach': reach, 'data_only_reach': {} if data_only_reach is None else data_only_reach,
            'test_packages': {test: (test_packages or {}).get(test, package_of(test)) for test in reach},
            'base_package_max_reach': base_package_max_reach, 'edge_diff': edge_diff,
            'test_count': count, 'source_files': len(sources),
            'edges': [list(edge) for edge in sorted(edges)], 'loc': weights,
            'dependents': dependents,
            'u_pct': 100 * sum(dependents.values()) / denominator if denominator else 0.0,
            'loc_u_pct': (100 * sum(weights[p] * n for p, n in dependents.items()) / (count * total_loc)
                          if count and total_loc else 0.0),
            'scc_max': len(largest), 'scc_members': largest, 'components': sccs,
            'reach_median': statistics.median(sizes) if sizes else 0,
            'reach_p90': sizes[max(0, math.ceil(.9 * len(sizes)) - 1)] if sizes else 0,
            'reach_max': max(sizes, default=0),
            'edge_groups': {'test_to_test': sorted(f'{a} -> {b}' for a, b in edges if a in reach and b in reach)}}


def baseline_record(live, baseline=None, *, tolerances=None):
    """Record minimum figures and budget; reject losses before calling this."""
    limits = dict(baseline['tolerances'] if baseline else DEFAULT_TOLERANCES)
    limits.update(tolerances or {})
    figures = {key: live[key] for key in limits}
    groups = {key: sorted(set(rows)) for key, rows in live.get('edge_groups', {}).items()}
    budget = math.ceil(live['reach_p90'])
    if baseline:
        figures = {key: min(value, baseline['figures'].get(key, value)) for key, value in figures.items()}
        budget = min(budget, baseline['reach_budget'])
        groups = {key: sorted(set(groups.get(key, ())) & set(rows))
                  for key, rows in baseline.get('edge_groups', {}).items()} | {
                      key: rows for key, rows in groups.items() if key not in baseline.get('edge_groups', {})}
    count = len(test_to_test_edges(live))
    if baseline:
        count = min(count, baseline.get('test_to_test_count', len(test_to_test_edges(baseline))))
    policy = {key: value for key, value in (baseline or {}).items()
              if key in {'test_to_test_strict_at_count', 'test_to_test_strict_by'}}
    return {'schema': SCHEMA, 'figures': figures, 'tolerances': limits,
            'reach_budget': budget, 'edge_groups': groups,
            'test_to_test': policy_mode(baseline or {}), 'test_to_test_count': count, **policy}


def regressions(live, baseline, allowlist=None):
    """Absolute SCC limit and forbidden edges, also enforced without history."""
    allowlist = allowlist or {}
    errors = []
    mode = policy_mode(baseline)
    if mode == 'reach':
        count = len(test_to_test_edges(live))
        old_count = baseline.get('test_to_test_count', len(test_to_test_edges(baseline)))
        if count > old_count + 5:
            errors.append(f'test_to_test count rose from {old_count} to {count} (maximum growth 5)')
    for key, old in baseline['figures'].items():
        value = live[key]
        tolerance = baseline['tolerances'][key]
        if key == 'scc_max' and value > old + tolerance and f'figure:{key}' not in allowlist:
            errors.append(f'{key} rose from {old:g} to {value:g} (tolerance {tolerance:g})')
    for group, rows in live.get('edge_groups', {}).items():
        if mode == 'reach' and group in TEST_EDGE_GROUPS:
            continue
        for edge in sorted(set(rows) - set(baseline.get('edge_groups', {}).get(group, ()))):
            if f'edge:{group}:{edge}' not in allowlist:
                errors.append(f'new {group} edge: {edge}')
    return errors


def stale_entries(live, baseline):
    """Require SCC gains to be recorded. A removed edge is a gain with nothing to record."""
    return [f'{key} fell from {old:g} to {live[key]:g}; record the gain'
            for key, old in baseline['figures'].items()
            if key == 'scc_max' and live[key] < old - baseline['tolerances'][key]]


def baseline_errors(current, previous):
    """Prevent editing the baseline to hide a regression."""
    errors = []
    if current.get('schema') != SCHEMA:
        errors.append('unsupported baseline schema')
    policy_mode(current)
    for key in ('test_to_test_count', 'test_to_test_strict_at_count'):
        if key in current and (type(current[key]) is not int or current[key] < 0):
            errors.append(f'{key} must be a nonnegative integer')
    if 'test_to_test_strict_by' in current:
        date.fromisoformat(current['test_to_test_strict_by'])
    if previous is None:
        return errors
    if current['tolerances'] != previous['tolerances']:
        errors.append('baseline tolerances changed')
    for key, value in previous['figures'].items():
        if key not in current['figures'] or current['figures'][key] > value:
            errors.append(f'baseline figure {key} may only shrink')
    if current['reach_budget'] > previous['reach_budget']:
        errors.append('reach budget may only shrink')
    if ('test_to_test_count' in previous and
            current.get('test_to_test_count', math.inf) > previous['test_to_test_count']):
        errors.append('test_to_test_count may only shrink')
    if previous.get('test_to_test') == 'strict' and policy_mode(current) == 'reach':
        errors.append('test_to_test may only switch from reach to strict')
    for group, rows in current.get('edge_groups', {}).items():
        if policy_mode(current) == 'reach' and group in TEST_EDGE_GROUPS:
            continue
        if set(rows) - set(previous.get('edge_groups', {}).get(group, ())):
            errors.append(f'baseline {group} exceptions may only shrink')
    return errors


def allowlist_errors(current, previous):
    errors = []
    for key, reason in sorted(current.items()):
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f'allowlist exception {key} needs a reason')
        if key not in previous or previous[key] != reason:
            errors.append(f'allowlist may only shrink: {key}')
    return errors


def shortest_hub_path(live, test, targets=None):
    """Shortest path to the most distant reachable hub, with stable ties.

    A hub has maximum fanout among the reachable source files. Among these,
    choose the greatest shortest-path distance from the test. If the graph
    source has no connecting evidence, say so instead of inventing an edge.
    """
    adjacency = _adjacency(live.get('path_edges', live['edges']))
    parent, depth, pending = {test: None}, {test: 0}, deque([test])
    while pending:
        node = pending.popleft()
        for target in sorted(adjacency.get(node, ())):
            if target not in parent:
                parent[target], depth[target] = node, depth[node] + 1
                pending.append(target)
    reachable = set(live['reach'][test] if targets is None else targets) & depth.keys()
    if not reachable:
        return f'{test} (no connecting edge evidence available)'
    hub = max(reachable, key=lambda p: (live['dependents'][p], depth[p], p))
    path = [hub]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return ' → '.join(reversed(path))


def _attribution(base, head, added, *, members=None):
    if members is not None:
        selected = sorted((a, b) for a, b in added if a in members and b in members)
    else:
        # An added edge can grow fanout when a head test reaches its source and
        # now reaches its target. Discard edges unrelated to any growing reach.
        growing = {test: set(files) - set(base['reach'].get(test, ())) for test, files in head['reach'].items()}
        selected = [(a, b) for a, b in added if any(
            b in gained and (a == test or a in head['reach'][test] or a not in head['dependents'])
            for test, gained in growing.items())]
    edges = ', '.join(f'{a} -> {b}' for a, b in selected) or 'none (population or source-set change)'
    growth = sorted(((n - base['dependents'].get(p, 0), p) for p, n in head['dependents'].items()
                     if n > base['dependents'].get(p, 0)), key=lambda row: (-row[0], row[1]))[:5]
    files = ', '.join(f'{p} +{n}' for n, p in growth) or 'none'
    return f'; added edges: {edges}; largest fanout growth: {files}'


def package_of(node):
    """Default package for a Bazel label or a relative path; adapters may override."""
    return node.rsplit(':', 1)[0] if ':' in node else node.rpartition('/')[0]


def package_max_reach(graph):
    result = {}
    for test, files in graph['reach'].items():
        package = graph.get('test_packages', {}).get(test, package_of(test))
        result[package] = max(result.get(package, 0), len(files))
    return result


def diff_edges(base, head):
    """Adapter helper producing the exact typed edge_diff input contract."""
    old, new = set(map(tuple, base['edges'])), set(map(tuple, head['edges']))
    result = {}
    for name, pairs, sources in [('added', new - old, head['loc']), ('removed', old - new, base['loc'])]:
        result[name] = {kind: [list(edge) for edge in sorted(pairs) if (edge[1] in sources) == leaf]
                        for kind, leaf in [('rule_to_rule', False), ('rule_to_source', True)]}
    return result


def _peer_matches(base, head, sources):
    """Yield each source that fits a base peer, its package and its gained consumers."""
    if not sources:
        return
    tests = base['reach'].keys() & head['reach'].keys()

    def consumers(graph):
        by_source = {source: set() for source in graph['loc']}
        for test in tests:
            for source in graph['reach'][test]:
                by_source[source].add(test)
        return by_source

    previous, current = consumers(base), consumers(head)
    peers = {}
    for source, users in previous.items():
        peers.setdefault(package_of(source), []).append(users)
    for source in sorted(sources):
        package = package_of(source)
        users = current[source]
        if any(users <= peer for peer in peers.get(package, ())):
            yield source, package, users - previous.get(source, set())


def inherited_sources(base, head):
    """New sources inherit a package if one base peer covers their existing-test consumers."""
    if base is None:
        return {}
    new_sources = head['loc'].keys() - base['loc'].keys()
    return {s: pkg for s, pkg, _ in _peer_matches(base, head, new_sources)}


def _adjacency(edges, *, reverse=False):
    adjacency = {}
    for a, b in edges:
        if reverse:
            a, b = b, a
        adjacency.setdefault(a, set()).add(b)
    return adjacency


def _walk(starts, adjacency):
    pending = list(starts)
    seen = set(pending)
    while pending:
        node = pending.pop()
        yield node
        for child in adjacency.get(node, ()):
            if child not in seen:
                seen.add(child)
                pending.append(child)


def validate_data_only_reach(graph):
    """Return the checked map of test IDs to data-only files in their reach."""
    rows = graph.get('data_only_reach')
    if type(rows) is not dict:
        raise ValueError('data_only_reach must map test IDs to lists of files')
    reach = graph['reach']
    for test, files in rows.items():
        if (type(test) is not str or test not in reach or type(files) is not list
                or any(type(file) is not str for file in files) or not set(files).issubset(reach[test])):
            raise ValueError(f'data_only_reach[{test!r}] must list only files in that test\'s reach')
    return rows


def promoted_sources(base, head, structural_added=None, *, non_production_sources=()):
    """Find staged sources whose gained consumers import or launch an entry caller in the base."""
    validate_data_only_reach(head)
    if base is None:
        return {}
    base_data_only_reach = validate_data_only_reach(base)
    base_edges = set(map(tuple, base['edges']))
    if structural_added is None:
        structural_added = set(map(tuple, head['edges'])) - base_edges
    else:
        structural_added = set(map(tuple, structural_added))
    if not structural_added:
        return {}
    base_prod = base['loc'].keys() - set(non_production_sources)
    production_edges = {(a, b) for a, b in base_edges if a in base_prod and b in base_prod}
    wired = {b for a, b in production_edges if package_of(a) != package_of(b)}
    staged = (base_prod & head['loc'].keys()).difference(_walk(wired, _adjacency(production_edges)))
    cross = {(a, b) for a, b in structural_added if a in base_prod and b in staged and package_of(a) != package_of(b)}
    if not cross:
        return {}
    internal = _adjacency((a, b) for a, b in production_edges | structural_added if a in staged and b in staged)
    entry_importers = {}
    for target, importers in _adjacency(cross, reverse=True).items():
        for source in _walk([target], internal):
            entry_importers.setdefault(source, set()).update(importers)

    base_reach = {t: set(base['reach'][t]).difference(base_data_only_reach.get(t, ()))
                  for t in base['reach'].keys() & head['reach'].keys()}
    promoted = {}
    for source, package, gained in _peer_matches(base, head, entry_importers):
        if gained and all(not entry_importers[source].isdisjoint(base_reach[t]) for t in gained):
            promoted[source] = package
    return promoted


def _causing_edges(head, added, targets, tests):
    edges = head.get('path_edges', head['edges'])
    reached = set(_walk(tests, _adjacency(edges)))
    ancestors = set(_walk(targets, _adjacency(edges, reverse=True)))
    return sorted((a, b) for a, b in added if a in reached and b in ancestors)


def importer_reach(graph, importer):
    """Adapters may classify non-runnable test helpers in their edge groups."""
    if importer in graph['reach']:
        return set(graph['reach'][importer])
    adjacency = _adjacency(graph.get('path_edges', graph['edges']))
    return set(_walk([importer], adjacency)) & graph['loc'].keys()


class _Comparison:
    """Edge and reach decisions shared by the verdict and its summary."""

    def __init__(self, base, head, baseline, *, edge_diff=None, test_packages=None,
                 base_package_max_reach=None, test_to_test=None, non_production_sources=()):
        self.mode = policy_mode(baseline, test_to_test)
        self.budget = baseline['reach_budget']
        self.packages = test_packages if test_packages is not None else head.get('test_packages', {})
        maxima = base_package_max_reach if base_package_max_reach is not None else head.get('base_package_max_reach')
        self.maxima = maxima if maxima is not None else package_max_reach(base) if base else {}
        changes = edge_diff if edge_diff is not None else head.get('edge_diff') or None
        if changes is None:
            self.added = set(map(tuple, head['edges'])) - (set(map(tuple, base['edges'])) if base else set())
        else:
            self.added = {tuple(edge) for kind in ('rule_to_rule', 'rule_to_source') for edge in changes['added'][kind]}
        self.test_errors = []
        allowed = set()
        if self.mode == 'reach':
            prior_edges = test_to_test_edges(base if base is not None else baseline)
            for edge in sorted(test_to_test_edges(head) - prior_edges):
                importer, target = edge.split(' -> ', 1)
                reached = importer_reach(head, importer)
                previous = importer_reach(base, importer) if base else set()
                _, limit = self.reach_limit(importer, previous)
                if len(reached) > limit:
                    self.test_errors.append(f'new test_to_test edge deepens package: {edge}; '
                                            f'reach {len(reached)} exceeds package max {limit}')
                else:
                    allowed.add((importer, target))
        self.structural = self.added - allowed
        self.promoted = promoted_sources(base, head, self.structural, non_production_sources=non_production_sources)
        self.inherited = inherited_sources(base, head)

    def reach_limit(self, test, previous):
        package = self.packages.get(test, package_of(test))
        return package, max(self.maxima.get(package, self.budget), len(previous))


def compare(base, head, baseline, *, changed_tests=(), allowlist=None, record_gains=False,
            test_packages=None, base_package_max_reach=None, edge_diff=None, edge_tolerance=0,
            test_to_test=None, non_production_sources=()):
    """Check package reach, structural growth and SCCs. U and LOC-weighted U are diagnostic.

    Omitted adapter inputs come from the measurements. Deterministic counts use zero tolerance by default.
    """
    change = _Comparison(base, head, baseline, edge_diff=edge_diff, test_packages=test_packages,
                         base_package_max_reach=base_package_max_reach, test_to_test=test_to_test,
                         non_production_sources=non_production_sources)
    return _errors(base, head, baseline, change, changed_tests, allowlist or {}, record_gains, edge_tolerance)


def _errors(base, head, baseline, change, changed_tests, allowlist, record_gains, edge_tolerance):
    policy = {**baseline, 'test_to_test': change.mode}
    # With history, strict means newly introduced edges at this PR's base.
    # This also permits the one-line switch after accepted transition edges.
    if base is not None:
        policy['edge_groups'] = {**baseline.get('edge_groups', {}),
                                 **{group: base.get('edge_groups', {}).get(group, []) for group in TEST_EDGE_GROUPS}}
    errors = regressions(head, policy, allowlist)
    if not record_gains:
        errors += stale_entries(head, policy)
    errors += change.test_errors
    exempt = change.inherited.keys() | change.promoted.keys()
    changed = set(head['reach']) - (base['reach'].keys() if base else set())
    changed |= set(changed_tests)
    if base is None:
        changed = set(head['reach'])
    for test in sorted(changed & head['reach'].keys()):
        own_base = set(base['reach'].get(test, ())) if base else set()
        package, limit = change.reach_limit(test, own_base)
        effective = set(head['reach'][test]) - (exempt - own_base)
        if len(effective) > limit and f'reach:{test}' not in allowlist:
            siblings = [t for t in base['reach'] if base.get('test_packages', {}).get(t, package_of(t)) == package] if base else []
            reference = max(siblings, key=lambda t: (len(base['reach'][t]), t), default=None)
            previous = set(base['reach'][reference]) if reference else own_base
            extra = effective - previous
            errors.append(f'{test} reach {len(effective)} exceeds budget {limit} (package {package}); '
                          f'extra sources: {", ".join(sorted(extra))}; '
                          + shortest_hub_path(head, test, extra))
    if base is None:
        return errors
    old_tests = set(base['reach']) & head['reach'].keys()
    # Fanout is judged as a count: the test -> existing source pairs of every
    # base test against those of the tests that remain, so an edge that moves to
    # another source while others go is not growth. A new test is judged only by
    # its reach budget, so adding one cannot change another change's verdict and
    # a merge-queue batch is judged as its parts are (tessera#2745).
    fanout_growth, affected_tests, net = {}, set(), 0
    for source in (base['loc'].keys() & head['loc'].keys()) - change.promoted.keys():
        previous = {t for t in base['reach'] if source in base['reach'][t]}
        current = {t for t in old_tests if source in head['reach'][t]}
        net += len(current) - len(previous)
        if len(current) > len(previous):
            fanout_growth[source] = len(current) - len(previous)
            affected_tests |= current - previous
    causes = (_causing_edges(head, change.structural, fanout_growth, affected_tests)
              if fanout_growth and net > edge_tolerance else [])
    if causes:
        files = ', '.join(f'{p} +{n}' for p, n in sorted(fanout_growth.items(), key=lambda row: (-row[1], row[0])))
        errors.append('existing source fanout grew: ' + files + '; added edges: '
                      + ', '.join(f'{a} -> {b}' for a, b in causes))
    reach_growth = {}
    for test in old_tests:
        previous = set(base['reach'][test])
        effective = set(head['reach'][test]) - (exempt - previous)
        if len(effective) > len(previous) + edge_tolerance:
            reach_growth[test] = effective - previous
    gained = set().union(*reach_growth.values()) if reach_growth else set()
    causes = _causing_edges(head, change.structural, gained, reach_growth) if gained else []
    if causes:
        errors.append('existing test reach grew: ' + ', '.join(f'{t} +{len(reach_growth[t])}' for t in sorted(reach_growth))
                      + '; added edges: ' + ', '.join(f'{a} -> {b}' for a, b in causes))
    # Check every component: an unrelated larger cycle can mask SCC growth.
    # Containment permits components to shrink or gain internal edges without
    # reporting a merger. Only edges crossing former components cause growth.
    old_component = {node: frozenset(row) for row in base['components'] for node in row}
    for component in head['components']:
        members = set(component)
        previous = old_component.get(component[0], frozenset())
        if len(members) <= 1 or members <= previous:
            continue
        causes = {(a, b) for a, b in change.added if a in members and b in members
                  and (a not in old_component or b not in old_component[a])}
        if causes and 'scc:' + ','.join(component) not in allowlist:
            errors.append(f'SCC grew or merged ({len(component)} nodes): {", ".join(component)}'
                          + _attribution(base, head, causes, members=members))
    for group, rows in head.get('edge_groups', {}).items():
        if change.mode == 'reach' and group in TEST_EDGE_GROUPS:
            continue
        for edge in sorted(set(rows) - set(base.get('edge_groups', {}).get(group, ()))):
            message = f'new {group} edge: {edge}'
            if f'edge:{group}:{edge}' not in allowlist and message not in errors:
                errors.append(message)
    return errors


def summary(base, head, budget, *, test_to_test='strict', non_production_sources=(), edge_diff=None,
            test_packages=None, base_package_max_reach=None):
    change = _Comparison(base, head, {'reach_budget': budget}, test_to_test=test_to_test, edge_diff=edge_diff,
                         test_packages=test_packages, base_package_max_reach=base_package_max_reach,
                         non_production_sources=non_production_sources)
    return _summary(base, head, change)


def _summary(base, head, change):
    budget = change.budget
    tests = sorted(set(head['reach']) - (base['reach'].keys() if base else set()))
    sizes = ', '.join(str(len(head['reach'][test])) for test in tests) or 'none'
    relation = '≤' if all(len(head['reach'][test]) <= budget for test in tests) else '>'
    reach_detail = f'reach {sizes} {relation} budget {budget}'
    if base is not None and tests:
        limits = [change.reach_limit(test, ())[1] for test in tests]
        if any(limit != budget for limit in limits):
            reach_detail = f'reach {sizes}; package max {", ".join(map(str, limits))}; global budget {budget}'
    hub_edges = sum(head['dependents'].get(target, 0) > head['test_count'] / 2 for _, target in change.added)
    last = f'{hub_edges} to a hub' if hub_edges else 'none to a hub'
    prior_u = f'{base["u_pct"]:.1f}%' if base else 'no base available'
    prior_scc = str(base['scc_max']) if base else 'no base available'
    additions = []
    for sources, action in ((change.inherited, 'new sources inherit'), (change.promoted, 'staged sources promoted into')):
        for package in sorted(set(sources.values())):
            files = [source for source, owner in sources.items() if owner == package]
            fraction = 100 * statistics.mean(head['dependents'][s] for s in files) / max(head['test_count'], 1)
            additions.append(f'{len(files)} {action} {package} fan-out {fraction:.0f}%')
    suffix = '; ' + '; '.join(additions) if additions else ''
    if change.mode == 'reach':
        old_count = len(test_to_test_edges(base)) if base else 0
        count = len(test_to_test_edges(head))
        suffix += f'; test→test edges {old_count} → {count} ({count-old_count:+d}, reach)'
    return (f'U {prior_u} → {head["u_pct"]:.1f}%, SCC max {prior_scc} → {head["scc_max"]}, '
            f'new tests {len(tests)} ({reach_detail}), new edges {len(change.added)}, {last}{suffix}')


def check(base, head, baseline_path, allowlist_path=None, *, changed_tests=(),
          base_allowlist=None, previous_baseline=None, write_baseline=False, explain=None,
          test_packages=None, base_package_max_reach=None, edge_diff=None, edge_tolerance=0,
          test_to_test=None, non_production_sources=()):
    """Run the check with caller-owned paths, printing a summary on pass or fail."""
    baseline_path = Path(baseline_path)
    baseline = json.loads(baseline_path.read_text())
    allowlist = json.loads(Path(allowlist_path).read_text()) if allowlist_path else {}
    change = _Comparison(base, head, baseline, edge_diff=edge_diff, test_packages=test_packages,
                         base_package_max_reach=base_package_max_reach, test_to_test=test_to_test,
                         non_production_sources=non_production_sources)
    print(_summary(base, head, change), flush=True)
    for reminder in policy_reminders(head, {**baseline, 'test_to_test': change.mode}):
        print(reminder, flush=True)
    errors = allowlist_errors(allowlist, base_allowlist if base_allowlist is not None else allowlist)
    errors += baseline_errors(baseline, previous_baseline)
    errors += _errors(base, head, baseline, change, changed_tests, allowlist, write_baseline, edge_tolerance)
    if errors:
        if write_baseline:
            print('refusing to record a loss:', file=sys.stderr)
        print('\n'.join(errors), file=sys.stderr)
        if explain is not None:
            affected = (set(head['reach']) - (base['reach'].keys() if base else set())) | set(changed_tests)
            if base is not None:
                affected.update(test for test, files in head['reach'].items()
                                if files != base['reach'].get(test))
                reverse = _adjacency(head['edges'], reverse=True)
                callers = {source for source, _ in change.added}
                affected.update(head['reach'].keys() & set(_walk(callers, reverse)))
            affected = sorted(affected & head['reach'].keys())
            # A broad regression can affect thousands of tests. Native explain
            # is an external process; bound diagnostic work independently of T.
            if len(affected) > 5:
                print(f'Mermaid blame: first 5 of {len(affected)} affected tests', file=sys.stderr)
            for test in affected[:5]:
                diagram = explain(test)
                if diagram:
                    print(f'```mermaid\n{diagram.rstrip()}\n```', file=sys.stderr)
        return 1
    if write_baseline:
        baseline_path.write_text(json.dumps(baseline_record(head, baseline), indent=2) + '\n')
    return 0


def _bazel_inputs(dependencies, test_targets, source_labels, manual_tests=(), loc=None):
    """Project a label graph onto source reach without losing its blame edges."""
    edges = {(source, target) for source, targets in dependencies.items() for target in targets}
    labels = set(dependencies) | {target for _, target in edges}
    sources = set(source_labels)
    tests = {}
    for test in sorted(set(test_targets) - set(manual_tests)):
        if test not in labels:
            raise ValueError(f'test target missing from dependency graph: {test}')
        seen, pending = {test}, [test]
        while pending:
            for target in dependencies.get(pending.pop(), ()):
                if target not in seen:
                    seen.add(target)
                    pending.append(target)
        tests[test] = seen & sources
    weights = {source: loc.get(source, 0) if loc is not None else 1 for source in sorted(sources)}
    return tests, edges, weights


def read_deps(path, test_targets, source_labels, *, manual_tests=(), loc=None):
    """Read bazel-diff v42 --depEdgesFile (label -> direct dependency labels).

    test_targets comes from ``tests(//...)``; remove manual-tagged targets with
    manual_tests, or filter them in the caller's query. source_labels comes
    from --includeTargetType's SourceFile hashes or a source-file query. Do
    not guess source types from extensions: generated files and rules can
    share those names. If deps.json omits source-file labels, use read_query
    on one streamed_jsonproto ``deps(tests(//...))`` query per revision.
    """
    dependencies = json.loads(Path(path).read_text())
    if not isinstance(dependencies, dict) or any(
            not isinstance(source, str) or not isinstance(targets, list)
            or any(not isinstance(target, str) for target in targets)
            for source, targets in dependencies.items()):
        raise ValueError('deps.json must map labels to lists of dependency labels')
    labels = set(dependencies) | {target for targets in dependencies.values() for target in targets}
    if source_labels and not (set(source_labels) & labels):
        raise ValueError('deps.json has no source-file labels; use the Bazel query fallback')
    return _bazel_inputs(dependencies, test_targets, source_labels, manual_tests, loc)


def read_query(path, *, test_targets=None, loc=None):
    """Fallback: Bazel query --output=streamed_jsonproto over deps(tests(//...)).

    One record per line. Rule inputs retain the paths through libraries;
    sourceFile records identify leaves; manual tests remain as dependencies
    but are excluded from the test population. The optional explicit test
    population supports custom rules whose class does not end in _test.
    """
    dependencies, sources, tests, manual = {}, set(), set(), set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if 'sourceFile' in record:
            name = record['sourceFile']['name']
            sources.add(name)
            dependencies.setdefault(name, [])
        elif 'rule' in record:
            rule = record['rule']
            name = rule['name']
            dependencies[name] = rule.get('ruleInput', [])
            if rule.get('ruleClass', '').endswith('_test'):
                tests.add(name)
            if any(attribute.get('name') == 'tags' and 'manual' in attribute.get('stringListValue', [])
                   for attribute in rule.get('attribute', [])):
                manual.add(name)
    return _bazel_inputs(dependencies, tests if test_targets is None else test_targets, sources, manual, loc)
