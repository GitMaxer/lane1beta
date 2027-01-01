"""Experimental, read-only VSA 2.0 information typing.

The global UKC runner imports every subpackage under hmce as a top-level
unittest discovery package. Defer canonical imports until API access; otherwise
package discovery would attempt a relative import beyond the top-level root.
"""
from importlib import import_module

__all__ = ["Annotation", "Example", "Projector", "Proposal", "Policy"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(
        "experiments.knowledge_core_unification.hmce.vsa2_projector.projector"
    ), name)
