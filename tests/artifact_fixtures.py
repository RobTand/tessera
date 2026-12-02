"""Build wire artifacts from fixed bytes for tests."""

import hashlib

from tessera.container import serialize
from tessera.grammar import bresenham_rate_schedule, root_from_q256
from tessera.layout import TerminalSpec, build_plane_region, build_planes, build_terminal
from tessera.manifest import ArrangementMode, BranchIdentity, ContainerClass, Geometry, Manifest, RotationState
from tessera.planes import PlaneKind, PlaneLayout

ALPHABET_BLOB = bytes(range(16))
DESCENDANT_BLOB = bytes(range(32))


def make_geometry(rows=8, columns=32, superblock_columns=8):
    return Geometry(
        rows=rows, columns=columns, superblock_columns=superblock_columns,
        group_weights=32, half_weights=16, quantizable_params=rows * columns,
    )


def make_artifact(q256=512, rows=8, columns=32, superblock_columns=8,
                  layout=PlaneLayout.LADDER):
    """Build a wire artifact and its terminal ladder.

    Minor 7 puts refinement before completion, so T-C3 includes both.
    The legacy order permits completion without refinement. test_slice_unit pins both layouts.
    """
    geometry = make_geometry(rows, columns, superblock_columns)
    root = root_from_q256(q256)
    rates = bresenham_rate_schedule(root, columns)
    payloads = {
        PlaneKind.ALPHABET: ALPHABET_BLOB,
        PlaneKind.DESCENDANT: DESCENDANT_BLOB,
    }
    planes = build_planes(
        geometry, rates, ALPHABET_BLOB, DESCENDANT_BLOB,
        max_released=4, payloads=payloads, layout=layout,
    )
    plane_region = build_plane_region(planes, payloads)

    full = tuple(3 - rate for rate in rates)
    if layout is PlaneLayout.LADDER:
        c3 = TerminalSpec("t-c3", full, with_scale_base=True,
                          with_scale_refine=True, with_diagonals=True)
    else:
        c3 = TerminalSpec("t-c3", full, with_scale_base=True)
    specs = [
        TerminalSpec("t-po2", (0,) * columns, with_scale_base=True),
        c3,
        TerminalSpec(
            "t-nvfp4", full, released_positions=4,
            with_scale_base=True, with_scale_refine=True, with_diagonals=True,
        ),
    ]
    terminals = tuple(
        build_terminal(geometry, rates, spec, planes,
                       len(ALPHABET_BLOB), len(DESCENDANT_BLOB), plane_region=plane_region)
        for spec in specs
    )

    manifest = Manifest(
        encoder_profile_id=hashlib.sha256(b"profile").digest(),
        branch=BranchIdentity(
            unit_id="layers.0.mlp.down_proj",
            root_q256=q256,
            rotation=RotationState.NONE,
            container=ContainerClass.GRIDBOOK,
        ),
        geometry=geometry,
        arrangement=ArrangementMode.BRESENHAM,
        rates=rates,
        planes=planes,
        terminals=terminals,
        payload_digest=hashlib.sha256(plane_region).digest(),
        layout=layout,
    )
    return manifest, plane_region, serialize(manifest, plane_region)
