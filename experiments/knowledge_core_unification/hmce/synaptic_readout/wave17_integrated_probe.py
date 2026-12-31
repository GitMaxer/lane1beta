"""Re-evaluate detached components against whichever integrated HKB is supplied.

This does not use or weaken the historical HKB pin in the donor experiment CLI;
it records the actual imported digest instead. No Flat ticks or speech.
"""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from ... import hkb
from . import hkb_probe, pair_probe


def main():
    h = sha256()
    for path in sorted(Path(hkb.__file__).parent.glob("*.py")):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(path.name.encode() + b"\0" + sha256(data).digest())
    torch.set_num_threads(1)
    torch.manual_seed(0)
    # One historical regression plus a fresh, fixed seed. No outcome selection.
    rows = [hkb_probe.experiment(seed) for seed in (9803, 10201)]
    pairs = [dict(fraction=f, row=pair_probe.experiment(10201, f, "relative")) for f in (.25, .15)]
    print(json.dumps({
        "scope": "integrated component CPU replay, not historical pin or native Flat speech",
        "hkb_digest": h.hexdigest(), "torch": str(torch.__version__),
        "numpy": np.__version__, "rows": rows, "pairs": pairs,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
