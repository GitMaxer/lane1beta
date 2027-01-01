"""Three case histories, including one explicitly unresolved question."""
import json
from .formulas import trial

if __name__ == "__main__":
    for kind in ("compound", "alias", "twins"):
        print(json.dumps(trial(kind, 7100, trace=True), indent=2, allow_nan=False))
