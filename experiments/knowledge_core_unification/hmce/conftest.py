"""Use UKC's pinned import paths for direct pytest runs as well as smoke."""

import sys

from experiments.knowledge_core_unification.global_merge.smoke import BASE, SHARED

sys.path.extend(map(str, (*SHARED, BASE / "ca3")))

sys.path.extend(
    str(BASE.parent / "hmce" / part) for part in ("typed_atlas", "ukc_bridge")
)
