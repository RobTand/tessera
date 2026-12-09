"""Every caller of the construction census's ``build_model`` unpacks what it returns."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_census_build_model_caller_unpacks_what_it_returns():
    """Astra R1 P1-3 on #2770: build_model gained the model config it built (the draft's
    under --draft-mtp) and three GLM control scripts still unpacked three values."""
    tree = ast.parse((ROOT / "tools" / "tessera_construction_census.py").read_text())
    build, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "build_model")
    arity, = {len(node.value.elts) for node in ast.walk(build)
              if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple)}
    callers = (ROOT / "experiments" / "glm_native_construction.py",
               ROOT / "experiments" / "glm_repeated_expert_control.py",
               ROOT / "experiments" / "glm_packed_moe_control.py")
    for path in callers:
        unpacked = [len(node.targets[0].elts) for node in ast.walk(ast.parse(path.read_text()))
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple)
                    and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "census.build_model"]
        assert unpacked and set(unpacked) == {arity}, (path.name, unpacked, arity)
