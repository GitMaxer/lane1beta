"""Run receiver tests, guard tests and the paired panel in one process."""
import os
from pathlib import Path
import sys
import unittest


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the upstream panel assertions are active")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

    here = Path(__file__).resolve().parent
    core = here.parent
    experiments = core.parent
    fabric = experiments / "multidimensional_knowledge" / "fabric"
    paths = (here, core / "next_index", core / "core", core / "vendored_frontier",
             experiments / "relational_fiber", fabric / "integrated", fabric,
             core / "relation_panel")
    sys.path[:0] = list(map(str, paths))
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ("test_knowledge_core", "test_indexed_core", "test_lineage"))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    import lineage_panel
    lineage_panel.main()


if __name__ == "__main__":
    main()
