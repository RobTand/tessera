"""The decoder each fused routed library's class launch stamps, by library key.

A torch-free leaf, so the launch table (``serving.dispatch_spec``), the census
names (``serving.telemetry``) and the published ``lane.decoder``
(``serving.ext``) read one string.
"""

ROUTED_WINDOW_CLASS_DECODERS = {
    "e4m3": "native_routed_window_classes",
    "e4m3mma": "native_routed_window_classes_e4m3mma",
    "value": "native_routed_window_classes_bf16",
}
