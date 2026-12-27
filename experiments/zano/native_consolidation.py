"""Wave40c compatibility domain for the isolated CPU consolidation controller."""
from dataclasses import replace
import hashlib
from pathlib import Path
import neuroenergetic_consolidation
from native_meta_memory import current_domain


def consolidation_domain():
    base = current_domain()
    h = hashlib.sha256(base.implementation.encode("ascii"))
    for path in (Path(__file__), Path(neuroenergetic_consolidation.__file__)):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return replace(base, implementation=h.hexdigest(),
                   protocol="cpu-b1-held-exact-epoch-consolidation-selected-v1")
