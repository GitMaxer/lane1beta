"""One UKC-backed revision, its rollback and donor withdrawal."""

from __future__ import annotations

import json

from .context_probe import _mixed
from .law_demo import _stream
from .law_probe import _world


def demo():
    w = _world(8309)
    stream, revoke = _stream(w)
    lab = stream.law_space(4)
    task = _mixed(w, 8311, 2)
    parent = lab.verify(*task.initial).contexts()
    update = parent.evolve(*task.update)
    model = update.model
    x = task.novel[0].before
    familiar = task.familiar[0].before
    info = {
        "status": update.status,
        "contexts": len(model.variants),
        "position": model.variants[-1].position,
        "routes": [model.locate(v) for v in (familiar, x)],
        "rollback": model.rollback() is parent,
        "before": model.predict(x).status,
        "execution": model.execution_permitted,
    }
    revoke()
    info.update(
        after=model.predict(x).status,
        prior=parent.predict(familiar).status,
        stale_windows=len(stream.stale),
    )
    return info


if __name__ == "__main__":
    print(json.dumps(demo(), sort_keys=True, allow_nan=False))
