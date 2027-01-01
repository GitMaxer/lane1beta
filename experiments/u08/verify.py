"""Offline replay of paired controls, decisions, test metrics and follow-ups."""
import json
from pathlib import Path
import numpy as np
from ..verify import check
from .chamber import ROLES
from .trials import run

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u08"


def _technical(observed):
    """Reconstruct the failed random baseline without using it for comparison."""
    plans = []
    for row in observed["paired"]:
        active = row["plans"]["active"]
        legacy = list(ROLES)
        np.random.default_rng(row["seed"]).shuffle(legacy)
        if set(legacy[:3]) != set(active):
            raise ValueError("unexpected legacy permutation")
        plans.append(dict(seed=row["seed"], active=active, random=legacy[:3]))
    summary = observed["summary"]
    technical = {k: summary[k] for k in ("observational", "active", "followup")}
    technical["random"] = summary["active"]
    technical["error"] = dict(summary["error"], random=summary["error"]["active"])
    return dict(summary=technical, plans=plans)


def verify():
    def stored(name):
        return json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))

    for start in (8100, 8200):
        observed = json.loads(json.dumps(run(start), allow_nan=False))
        if start == 8100:
            check(_technical(observed), stored("technical"), "technical")
            print("technical permutation reproduced", flush=True)
        check(observed, stored(f"trials{start}"), str(start))
        print(start, "OK", len(observed["paired"]), "paired seeds", flush=True)


if __name__ == "__main__":
    verify()
