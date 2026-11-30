"""Assemble one receipt for a roster of native test shards."""

from collections.abc import Mapping
from pathlib import Path

import tools.merge_suite as merge_suite


def assemble_shard_receipt(checkout: Path, receipt_dir: Path, *,
                           expected: Mapping[str, str]) -> dict:
    """Map each scheduled shard name to its merge-suite arm type.

    Supply the roster from the schedule, not from the published files.
    """
    records = []
    for name, arm in expected.items():
        record = merge_suite._resume(name, merge_suite.ARMS[arm], receipt_dir)
        # Report a refused binding as a publication error to the receipt owner.
        if record.get("binding_refusal") and not record["publication_errors"]:
            record["publication_errors"].append(record["binding_refusal"])
        records.append(record)
    return merge_suite._assemble_receipt(records, checkout, assembled_by="shard-resume")
