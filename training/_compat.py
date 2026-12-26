"""Compatibility for the historical root and tools/ entry-point names."""
from importlib import import_module
import runpy
import sys


def entry(namespace: dict, canonical: str) -> None:
    """Keep old imports identical to canonical modules and preserve CLI arguments.

    Do not copy/import * (private symbols and mutable BPE globals are public
    compatibility obligations). Existing fully qualified pickle references
    continue to resolve through the old module name.
    """
    old_name = namespace["__name__"]
    if old_name == "__main__":
        runpy.run_module(canonical, run_name="__main__", alter_sys=True)
    else:
        module = import_module(canonical)
        sys.modules[old_name] = module
        # Also support a legacy module object opened directly by path. Keep
        # its own metadata while forwarding attribute access to the owner.
        namespace["__getattr__"] = lambda name: getattr(module, name)
        namespace["__dir__"] = lambda: dir(module)
