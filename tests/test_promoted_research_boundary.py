"""Research probes are explicit tools, not active physiology or trainer dependencies."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_native_runtime_and_trainer_do_not_import_promoted_probe_namespace():
    for directory in ("ziwago", "training"):
        for path in (ROOT / directory).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                    if node.module == "tools":
                        names += ["tools." + alias.name for alias in node.names]
                elif isinstance(node, ast.Call) and node.args:
                    # Detect direct dynamic imports with a literal namespace.
                    fn = node.func
                    if ((isinstance(fn, ast.Name) and fn.id in ("import_module", "__import__"))
                            or (isinstance(fn, ast.Attribute) and fn.attr == "import_module")):
                        arg = node.args[0]
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            names = [arg.value]
                assert not any(n == "tools.probes" or n.startswith("tools.probes.")
                               for n in names), path
