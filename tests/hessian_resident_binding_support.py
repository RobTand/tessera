"""Shared fixtures for hessian resident binding tests."""
from tessera.export import ActivationSource
from reuse_authority_fixture import CANONICAL_CAPTURE


def counted(monkeypatch, module, name):
    """Count calls to ``module.name`` and keep its behaviour."""
    original = getattr(module, name)
    calls = []

    def observed(*args, **kwargs):
        calls.append(args[0] if args else None)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, observed)
    return calls


def bound_source(handoff, H, **settings):
    settings.setdefault('ldlq_sigma', None)
    return ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE, resident_hessians=H, **settings)


def encode_kwargs(source, unit='a.weight', columns=4, device='cpu'):
    """``for_unit`` as the existing reference tests call it on this fixture.

    The device is a parameter and not a constant, because ``for_unit`` moves H
    to the device it is asked for: asking for 'cpu' against a CUDA resident
    tensor stages a host copy, and the metric that comes back is then correctly
    a different object from the one served.
    """
    from tessera.manifest import ScalePlaneKind

    return source.for_unit(unit, columns, device, scale_plane=ScalePlaneKind.CHANNEL)
