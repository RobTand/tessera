"""Self-contained controls for serving exports and producer caches."""


def legacy_export(patch):
    """Keep the original producer bytes for a minor-7 checkpoint without a sidecar."""
    from tessera import embedding_export, export_serving

    patch.setattr(export_serving, "SHARED_ALPHABET_SCHEMA_MINOR", 7)
    for writer in (export_serving, embedding_export):
        patch.setattr(writer, "stored_unit", lambda blob, body, tables, observed_wire=None: blob)


def inline_unit(out, member):
    from tessera.shared_alphabet import checkpoint_tables, hydrate_shared_alphabet
    from tessera.unit_codec import window_table_bytes

    return hydrate_shared_alphabet(member.blob, checkpoint_tables(out), window_table_bytes)
