"""Restore vLLM and the quantization config after each stubbed test module."""
import sys

import pytest


#: Modules whose binding this file replaces and must restore.  ``ops`` and the
#: route modules are deliberately NOT here: ``ops`` registers two
#: ``torch.library.custom_op``s at import and a second import raises.
_ISOLATED = ("tessera.serving.config",)


def _is_isolated(name: str) -> bool:
    return name == "vllm" or name.startswith("vllm.") or name in _ISOLATED


def runtime_fixture(install_stubs):
    @pytest.fixture(scope="module", autouse=True)
    def runtime_modules():
        import tessera.serving as package

        before = {name: mod for name, mod in sys.modules.items() if _is_isolated(name)}
        missing = object()
        package_attr = getattr(package, "config", missing)
        try:
            for name in list(sys.modules):
                # Only a stub (no ``__file__``) may be REMOVED: importing real vLLM
                # registers opaque types with Torch that no sys.modules bookkeeping
                # can undo, so a second import of it dies.
                if _is_isolated(name) and (name in _ISOLATED
                                           or getattr(sys.modules.get(name), "__file__", None) is None):
                    sys.modules.pop(name, None)
            vars(package).pop("config", None)
            install_stubs()
            from tessera.serving.config import TesseraConfig
            yield TesseraConfig
        finally:
            for name in list(sys.modules):
                if _is_isolated(name) and (name in _ISOLATED
                                           or getattr(sys.modules.get(name), "__file__", None) is None):
                    sys.modules.pop(name, None)
            vars(package).pop("config", None)
            sys.modules.update(before)
            if package_attr is not missing:
                setattr(package, "config", package_attr)

    return runtime_modules
