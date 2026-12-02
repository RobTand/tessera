"""Load the experiment in Python processes started by the opt-in launcher."""
import os

if "TESSERA_EXP_NVFP4_TERMS" in os.environ:
    try:
        from expert_hook import install
        install(int(os.environ["TESSERA_EXP_NVFP4_TERMS"]))
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)
