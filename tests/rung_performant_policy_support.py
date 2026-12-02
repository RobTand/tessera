"""Shared fixtures for rung performant policy tests."""
from rung_allowability_support import fixture_v2
from tessera.rung_allowability import measured_geometry_classes, PERFORMANT_POLICY


def v3_fixture():
    table = fixture_v2()
    table['schema'] = 'fleet.rung_allowability.v3'
    table['performant_policy'] = dict(PERFORMANT_POLICY)
    table['scope']['shapes'] = [{'kernel_kind': 'dense', 'shape_id': 'o', 'rows': 512, 'columns': 256, 'mode': 2}]
    for row in table['rungs']:
        measurement = row['measurements'][0]
        measurement['evidence'].update(rows=512, columns=256, mode=2, routing='none')
        rates = [3] if row['rung'] == 768 else [3, 4]
        measurement['geometry']['decode_width']['run_widths'] = rates
        measurement['geometry']['alignment'].update(lane_bits=[8 * r for r in rates], half_bytes=[8 * r for r in rates],
            lane_ends_on_word=[8 * r % 32 == 0 for r in rates], half_copy=['copy' for _r in rates])
    table['geometry_classes'] = measured_geometry_classes(table)
    return table
