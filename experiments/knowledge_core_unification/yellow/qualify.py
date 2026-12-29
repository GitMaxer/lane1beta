"""Read-only combined UKC qualification; no native activation or source repinning.

Each suite runs in a fresh process with its own directory first on PYTHONPATH.
This avoids cross-lane imports of generic modules such as benchmark.py.
The original pins and every inherited experiment are left untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUITES = (
    ("pole_witness", 3), ("pole_writer", 7), ("pole_reader", 8),
    ("native_pilot", 4), ("native_role_atlas", 4), ("context_transport", 5),
    ("collision_taxonomy", 2), ("core", 12), ("next_index", 9),
    ("role_mean_control", 6),
)
PATHS = (
    "source/main", "source/frontier", "source/zano13/experiments/relational_fiber",
    "source/main/experiments/multidimensional_knowledge/fabric",
    "source/main/experiments/multidimensional_knowledge/fabric/integrated",
    "core", "chart", "pole_witness", "pole_writer", "pole_reader", "native_pilot",
    "native_pilot/stable_address", "context_transport", "native_bridge", "native_sidecar",
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def verify_pins() -> dict[str, int]:
    result = {}
    pins = json.loads((ROOT / "SOURCE_PINS.json").read_text())
    for lane, pin in pins.items():
        for path, digest in pin["files"].items():
            target = ROOT / "source" / lane / path
            require(target.is_file() and not target.is_symlink() and
                    hashlib.sha256(target.read_bytes()).hexdigest() == digest,
                    f"missing or altered pinned source: {lane}/{path}")
        result[lane] = len(pin["files"])
    return result


def run(directory: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in (directory, *PATHS)))
    # No shell, external command, import from ambient PYTHONPATH or auto-download.
    return subprocess.run([sys.executable, *args], cwd=ROOT / directory, env=env,
                          capture_output=True, text=True, timeout=120, check=False)


PIN_CHECK = '''
import hashlib, inspect, json
from pathlib import Path
import stable_scoped_query as stable, role_support_candidate as support, transport, reader, scoped_writer
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
root = Path.cwd().parent
rows = [
 (inspect.getsourcefile(Flat), 'source/main/ziwago/organism/flat.py', transport.FLAT_SHA),
 (stable.__file__, 'native_pilot/stable_address/stable_scoped_query.py', transport.CONTROLLER_SHA),
 (support.__file__, 'native_pilot/stable_address/role_support_candidate.py', transport.SUPPORT_SHA),
 (reader.__file__, 'pole_reader/reader.py', stable.READER_SHA),
 (scoped_writer.__file__, 'native_pilot/scoped_writer.py', '9a87c74ac8445f554800cb38b07c69cd31f9ceace853d3f728ad7fb3fc5edc5b'),
]
result = {}
for actual, relative, expected in rows:
    path = Path(actual).resolve()
    if path != (root / relative).resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('unqualified dependency ' + relative)
    result[relative] = expected
print(json.dumps(result, sort_keys=True))
'''


def qualify() -> dict:
    pins = verify_pins()
    check = run("yellow", ["-c", PIN_CHECK])
    require(check.returncode == 0, f"stable transport pin/import failure:\n{check.stderr}")
    resolved = json.loads(check.stdout)
    results = {}
    for directory, expected in SUITES:
        proc = run(directory, ["-m", "unittest", "discover", "-s", ".", "-p", "test_*.py", "-v"])
        match = re.search(r"^Ran (\d+) tests? in ", proc.stderr, re.MULTILINE)
        require(proc.returncode == 0 and match is not None and int(match[1]) == expected
                and proc.stderr.rstrip().endswith("OK"),
                f"suite {directory}: expected {expected} exact tests, got\n{proc.stdout}\n{proc.stderr}")
        results[directory] = expected
    proc = run("native_persistence", ["roundtrip_component.py"])
    require(proc.returncode == 0, "native persistence failed:\n" + proc.stderr)
    observed = json.loads(proc.stdout)
    prior = json.loads((ROOT / "native_persistence/root_component.jsonl").read_text())
    # Compare ALL published scientific fields. Only timing and peak process RSS may vary;
    # a different schema or digest is a refusal, not a silently refreshed baseline.
    exclude = {"seconds", "peak_kib"}
    scientific = lambda x: {k: v for k, v in x.items() if k not in exclude}
    require(scientific(observed) == scientific(prior), "native roundtrip scientific receipt differs")
    require(observed["status"] == "ACTUAL_DISPOSABLE_READOUT_COMPONENT_ROUNDTRIP_PASS" and
            observed["full_flat_restart"] is False and observed["release_permitted"] is False,
            "unexpected native roundtrip disposition")
    return {"status": "COMBINED_COMPONENT_PASS", "source_pins": pins,
            "stable_transport_dependencies": resolved, "suites": results,
            "test_count": sum(results.values()), "native_roundtrip_science": scientific(observed),
            "full_flat_learning_executed": False, "full_flat_restart": False,
            "execution_permitted": False, "release_permitted": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "refusing to overwrite an existing receipt")
    receipt = qualify()
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, sort_keys=True, indent=2)
        handle.write("\n")
    print(receipt["status"], receipt["test_count"], "tests; exact native roundtrip")


if __name__ == "__main__":
    main()
