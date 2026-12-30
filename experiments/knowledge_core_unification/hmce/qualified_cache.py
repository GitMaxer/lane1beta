"""Research-only read-through cache for HMCE1 AtlasRouter.

Every call re-resolves all training cues and complete typed evidence. The
cache contains a derived model, not an authority or a persisted owner. No
concurrent writer support; no change to the original donor implementation.
"""
from __future__ import annotations

from .atlas import AtlasRouter, PARAMETERS, _profile
from .memory import HMCE
from .schema import AXES


class QualifiedAtlasRouter(AtlasRouter):
    """Reuse a classifier only after fresh, exact in-process evidence comparison."""
    def __init__(self, bridge, scope, role, examples):
        super().__init__(bridge, scope, role, examples)
        self._snapshot = None
        self._derived = None
        self.fit_rebuilds = 0

    def _read(self):
        # Do not let an externally reassigned router configuration use an old
        # model. The inherited API is single writer, not a concurrent lease.
        try:
            core = self.bridge.core
            scope, role = self.scope, self.role
            epoch = core.epochs.get(scope, 0)
            if not (type(self.examples) is tuple and 1 <= len(self.examples) <= self.bridge.cap):
                raise ValueError("bounded per-occurrence training cues required")
            views = []
            seen = set()
            for cues in self.examples:
                view = self.bridge.query(scope, cues, role,
                                         categories=tuple(AXES), parameters=PARAMETERS)
                if view.status != "observed_with_typed_view" or len(view.ukc_answer.occurrences) != 1:
                    raise ValueError("one current typed UKC occurrence required")
                identity = view.ukc_answer.identity
                if identity in seen:
                    raise ValueError("duplicate training identity")
                seen.add(identity)
                # Validate conflicting/malformed evidence before reuse, even if
                # future donor view equality excludes some metadata.
                profile = _profile(view)
                views.append((view, profile))
            if epoch != core.epochs.get(scope, 0):
                raise ValueError("scope changed during fresh resolution")
            snapshot = (self.bridge, core, self.bridge.atlas, self.bridge.owner,
                        scope, role, self.examples, epoch, tuple(views))
            if self._derived is not None and snapshot == self._snapshot:
                return self._derived
            memory = HMCE(core)
            for view, profile in views:
                memory.annotate(scope, view.ukc_answer.occurrences[0], role, profile)
        except Exception:
            # Never keep a formerly valid model available following a rejected
            # read. A new complete read must rebuild it after recovery.
            self._snapshot = self._derived = None
            raise
        self._snapshot, self._derived = snapshot, memory
        self.fit_rebuilds += 1
        return memory


class EpochQualifiedAtlasRouter(QualifiedAtlasRouter):
    """Fast path for *exact* single-writer v1 owners with monotone API epochs.

    Atlas.register/revoke/mint/block update/reclaim increment epoch, UKC.observe
    increments the scope epoch. Existing cue receipts and anchor vectors are
    immutable via their public APIs. Revalidate exact binding and all cue receipts
    at each use, plus Atlas owner/thread/task liveness. Private state corruption,
    monkeypatching, and concurrent writers are out of this experimental contract.
    Any observed epoch change triggers a complete fresh read, never a partial fit.
    """
    def __init__(self, bridge, scope, role, examples):
        super().__init__(bridge, scope, role, examples)
        self._epoch_key = None

    def _key(self):
        from typed_view import TypedKnowledgeView
        from typed_atlas import Atlas,Owner
        from knowledge_core import KnowledgeCore,Cue
        b=self.bridge; core=b.core; atlas=b.atlas
        if (type(b) is not TypedKnowledgeView or type(core) is not KnowledgeCore
            or type(atlas) is not Atlas or type(b.owner) is not Owner
            or type(self.examples) is not tuple or not 1<=len(self.examples)<=b.cap
            or any(type(cs) is not tuple or not 1<=len(cs)<len(core.roles)
                   or any(type(c) is not Cue for c in cs) for cs in self.examples)):
            raise ValueError("exact bounded single-writer HMCE owners and cues required")
        atlas._check(b.owner)
        return (b,core,atlas,b.owner,self.scope,self.role,self.examples,
                core.epochs.get(self.scope,0),atlas.epoch)

    def _read(self):
        try:
            key=self._key()
            if self._derived is not None and key==self._epoch_key:
                # Bindings and source pins are exact local handles, not just
                # value equality. Recheck all current witness handles and cues.
                views=self._snapshot[-1]
                if (all(self.bridge._valid(v.binding) for v,_ in views)
                    and all(self.bridge.core._cue_valid(self.scope,c)
                            for cs in self.examples for c in cs)):
                    return self._derived
            result=super()._read()
            if key!=self._key():
                raise ValueError("owner changed during fresh resolution")
            self._epoch_key=key
            return result
        except Exception:
            self._epoch_key=self._snapshot=self._derived=None
            raise
