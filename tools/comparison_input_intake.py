#!/usr/bin/env python3
"""Bind a serve comparison's input intake to the actual audited export identity.

Published from the independently reviewed deployment intake (issue #885). The
deployment's input freeze keeps its own common-source and native-bank
authentication; this module is the export seam that freeze now drives: exact
owned arm .env files declare the export, the shared artifact-identity owner
(`comparison_arm_identity`) authenticates the audit roster and the
config/index/manifest bytes against it, and the comparison manifest is bound
to the derived export identity BEFORE anything is written.

Refusals happen before any output exists:
  - the common source must name an exact commit, whose
    ``src/tessera/serving/runtime_contract.json`` supplies the expected
    contract version;
  - the two arms must be distinct owned files binding exactly the same
    artifact/audit identity (same-artifact, ordered population);
  - a differing export source/contract requires an explicit
    --artifact-exception-reason; that string is a reviewed deviation record,
    never admission authority;
  - the audit roster must not change between identity derivation and
    publication;
  - each held finding, correction, review and receipt record must be bound
    by ``bind_record`` to the current repository, the exact current commit,
    the current title and body, and (for a receipt) the bytes of the current
    receipt file that ``--current`` names, never a path the held record names. A record held before a rebase refuses even when its tree and text
    are unchanged; a restamped commit breaks the record seal. Qualification
    reads no manifest and no exception reason, so neither the export
    exception nor the historical pathname-only mode can bypass it (#1195).

The binding records the export's serialized shard bytes, metadata bytes and
full-file bytes as separate currencies. Historical manifests without a
``tessera_artifact_binding`` field keep their explicit pathname-only model
check in the owner; a malformed or drifting new binding never falls back to
that historical mode. This intake is distinct from quality, native, admission
and serve authorization: no existing gate changes owner, and no serving
default, pin, image or panel changes here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparison_arm_identity as owner  # noqa: E402


def git(source, *args):
    return subprocess.check_output(['git', '-C', str(source), *args])


def frozen_blob(source, commit, relative):
    raw = git(source, 'show', f'{commit}:{relative}')
    if not raw:
        raise ValueError(f'common source differs from committed bytes: {relative}')
    return raw


def artifact_from_arms(reference_arm, candidate_arm, pin):
    """Use the existing shared owner for exact owned arm files and export metadata."""
    arms = owner.read_comparison_arms([reference_arm, candidate_arm], pin)
    if len(arms) != 2 or arms[0][1] != arms[1][1]:
        raise ValueError('matched arms must bind exactly the same artifact/audit')
    values = arms[0][1]
    identity = owner.export_identity(Path(values['ARM_ARTIFACT']), Path(values['ARM_AUDIT_ROSTER']),
                                     values['ARM_AUDIT_ROSTER_SHA256'])
    identity['arm_inputs'] = [arm[2] for arm in arms]
    return arms[0][0], arms[1][0], identity


RECORD_KINDS = ('finding', 'correction', 'review', 'receipt')


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def seal(record):
    return sha256(json.dumps({k: v for k, v in record.items() if k != 'seal'}, sort_keys=True).encode())


def malformed(record):
    """The first field of a record that does not match the grammar, or None."""
    if not isinstance(record, dict): return 'record'
    source = record.get('source') if isinstance(record.get('source'), dict) else {}
    def hexes(value, width):
        return isinstance(value, str) and re.fullmatch(f'[0-9a-f]{{{width}}}', value) is not None
    shape = {'kind': record.get('kind') in RECORD_KINDS, 'id': isinstance(record.get('id'), str) and record['id'] != '',
             'source': isinstance(record.get('source'), dict),
             'repository': isinstance(source.get('repository'), str) and source['repository'] != '',
             'commit': hexes(source.get('commit'), 40), 'title_sha256': hexes(record.get('title_sha256'), 64),
             'body_sha256': hexes(record.get('body_sha256'), 64),
             'receipt': hexes(record.get('receipt_sha256'), 64) if record.get('kind') == 'receipt'
             else 'receipt_sha256' not in record,
             'seal': hexes(record.get('seal'), 64)}
    return next((field for field, ok in shape.items() if not ok), None)


def bind_record(kind, record_id, repository, commit, title, body, receipt=None):
    """The one source-record grammar: exact source, content and receipt digests, and a seal over all of them."""
    record = {'kind': kind, 'id': record_id, 'source': {'repository': repository, 'commit': commit},
              'title_sha256': sha256(title.encode()), 'body_sha256': sha256(body.encode())}
    if receipt is not None:
        record['receipt_sha256'] = sha256(Path(receipt).read_bytes())
    record['seal'] = seal(record)
    if field := malformed(record):
        raise ValueError(f'cannot bind {kind} {record_id}: {field} does not match the source-record grammar')
    return record


def qualify_records(records, current, repository, commit):
    """Refuse any record not bound to the supplied current source, title, body and receipt bytes.

    Each refusal names the field, the held source and the current source."""
    def refuse(record, field):
        held = record.get('source') if isinstance(record, dict) else None
        held = f"{held.get('repository')}@{held.get('commit')}" if isinstance(held, dict) else 'none'
        name = f"{record.get('kind')} {record.get('id')}" if isinstance(record, dict) else 'record'
        raise ValueError(f'{name} {field} is not bound to the current source: held {held}, current {repository}@{commit}')
    if not isinstance(records, list) or not records:
        refuse(records, 'record')
    for record in records:
        if field := malformed(record): refuse(record, field)
        now = current.get(record['id']) if isinstance(current, dict) else None
        now = now if isinstance(now, dict) else {}
        digest = lambda key, read: isinstance(now.get(key), str) and (raw := read(now[key])) is not None \
            and sha256(raw) == record.get(key + '_sha256')
        receipt = lambda path: Path(path).read_bytes() if Path(path).is_file() else None
        checks = {'seal': record['seal'] == seal(record), 'repository': record['source']['repository'] == repository,
                  'commit': record['source']['commit'] == commit, 'title': digest('title', str.encode),
                  'body': digest('body', str.encode),
                  'receipt': record['kind'] != 'receipt' or digest('receipt', receipt)}
        if field := next((field for field, ok in checks.items() if not ok), None): refuse(record, field)


def intake(args):
    source = Path(args.source).resolve()
    commit = args.commit
    try:
        actual = git(source, 'rev-parse', commit + '^{commit}').decode().strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError('common source commit unavailable') from exc
    if actual != commit:
        raise ValueError('common source must name an exact commit')
    if args.records is not None:
        qualify_records(json.loads(Path(args.records).read_bytes()),
                        json.loads(Path(args.current).read_bytes()) if args.current else {}, args.repository, commit)
    contract_raw = frozen_blob(source, commit, 'src/tessera/serving/runtime_contract.json')
    contract = json.loads(contract_raw)
    contract_sha = sha256(contract_raw)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_bytes())
    reference_arm, candidate_arm, artifact = artifact_from_arms(args.reference_arm, args.candidate_arm, commit[:8])
    exception = artifact['export_commit'] != commit or artifact['contract_version'] != contract['contract_version']
    if exception and not args.artifact_exception_reason.strip():
        raise ValueError('different export source/contract requires an explicit root-reviewed artifact exception reason')
    manifest['identities']['tessera_candidate_commit'] = commit
    manifest['identities']['tessera_candidate_contract_sha256'] = contract_sha
    manifest['identities']['tessera_artifact'] = artifact['artifact']
    manifest['identities']['tessera_artifact_binding'] = artifact
    audit_raw = Path(artifact['audit_roster']).read_bytes()
    if sha256(audit_raw) != artifact['audit_sha256']:
        raise ValueError('audit roster changed before input publication')
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=False)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'artifact-audit.json').write_bytes(audit_raw)
    pin = commit[:8]
    env = {
        f'TS_PIN_{reference_arm}': pin, f'TS_PIN_{candidate_arm}': pin,
        'LEAD_BASE_ARM': reference_arm, 'LEAD_GATE_ARM': candidate_arm,
        'COMPARISON_MANIFEST': str(output / 'manifest.json'),
    }
    if exception:
        env.update({f'TS_{pin}_ARTIFACT_EXPORT_COMMIT': artifact['export_commit'],
                    f'TS_{pin}_ARTIFACT_CONTRACT_VERSION': str(artifact['contract_version']),
                    f'TS_{pin}_ARTIFACT_EXCEPTION_REASON': args.artifact_exception_reason})
    (output / 'pin-env.sh').write_text(''.join(f'export {key}={shlex.quote(value)}\n' for key, value in env.items()))
    files = {str(p): {'sha256': sha256(p.read_bytes()), 'bytes': p.stat().st_size}
             for p in output.iterdir()}
    result = {'common_commit': commit, 'contract_sha256': contract_sha, 'files': files,
              'artifact_identity': artifact,
              'status': 'input artifact intake only; not deployed, not live GO; '
                        'no quality, admission or serve authorization; source/native/quality gates keep their owners'}
    (output / 'FREEZE.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', required=True, help='common tessera source checkout owning the compared commit')
    ap.add_argument('--commit', required=True, help='exact common source commit')
    ap.add_argument('--manifest', required=True, help='existing comparison manifest JSON to bind')
    ap.add_argument('--reference-arm', required=True)
    ap.add_argument('--candidate-arm', required=True)
    ap.add_argument('--artifact-exception-reason', default='', help='Explicit root-reviewed deviation only; not admission authority')
    ap.add_argument('--output', required=True)
    ap.add_argument('--repository', default='', help='current source repository identity that held records bind')
    ap.add_argument('--records', help='JSON list of bind_record finding/correction/review/receipt records to qualify')
    ap.add_argument('--current', help='JSON map of record id to its current {title, body} and, for a receipt, '
                                      'the current receipt file path')
    print(json.dumps(intake(ap.parse_args()), indent=2))


if __name__ == '__main__':
    main()
