"""Strict opt-in, CPU-only verification of the detached roadmap (not native skill)."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

PIN = "4aa429014f4a06ddc96b5140081389e98d477b6b"
RUNTIME = "87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
PREFIX = "reports/research/native_validation_roadmap"
MAX_BYTES = 16 * 1024 * 1024
MAX_ARCHIVE_RAW = 32 * 1024 * 1024
BASAL_ARCHIVE_SHA = "831e9b9100073cf2ba6bdb539d9d7ae38a2558e925f9ee4539651840d0f2fc7f"
BASAL_MEMBER = "lane-basal-r71-v5.jsonl"
BASAL_RAW_SHA = "cd7a39e5fc3c591c0ef9b05770c703ec2d31f9916a3ee506e6e5f92af083a0fd"
BASAL_RAW_SIZE = 307486
SNAPSHOT_ARCHIVE_SHA = "7aced5d18d2bf711c4b860fe25b62325e4986e5e6b5e1d9938cc9e88bd92fa58"
SNAPSHOT_ARCHIVE_SIZE = 46630
MARKER = "ROADMAP_RESULT:"
TIMEOUT = 120

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def bounded_read(path, limit=MAX_BYTES):
    require(path.is_file() and not path.is_symlink(), f"missing or nonregular artifact: {path}")
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    require(len(raw) <= limit, f"oversized artifact: {path}")
    return raw

def checked(path, expected, size=None):
    raw = bounded_read(path)
    require(sha(raw) == expected, f"SHA256 mismatch: {path}")
    if size is not None:
        require(len(raw) == size, f"size mismatch: {path}")
    return raw

def gunzip(raw, limit=MAX_ARCHIVE_RAW):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        result = stream.read(limit + 1)
    require(len(result) <= limit, "oversized gzip output")
    return result

def read_exact_member(raw, name, size, expected):
    # Never extract a filesystem path; pin compressed bytes before this stage.
    stream = io.BytesIO(gunzip(raw))
    result = None
    with tarfile.open(fileobj=stream, mode="r:") as archive:
        for member in archive:
            if member.name != name:
                continue
            require(result is None, "duplicate archive member")
            require(member.isfile() and not member.issparse(), "archive member not a regular file")
            require(member.size == size, "archive member size mismatch")
            f = archive.extractfile(member)
            require(f is not None, "no member bytes")
            with f:
                result = f.read(size + 1)
            require(len(result) == size and sha(result) == expected, "archive member mismatch")
    require(result is not None, "expected archive member missing")
    return result

def safe_path(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and ".." not in p.parts, f"unsafe relative path: {relative}")
    full = root / p
    require(full.resolve().is_relative_to(root.resolve()), f"path escapes root: {relative}")
    require(not any((root / Path(*p.parts[:i])).is_symlink() for i in range(1,len(p.parts)+1)),
            f"symlink prohibited: {relative}")
    return full

def json_rows(raw, jsonl):
    def bad_constant(name):
        raise ValueError(f"nonfinite JSON value: {name}")
    if jsonl:
        lines = raw.splitlines()
        require(bool(lines), "empty JSONL")
        return [json.loads(line, parse_constant=bad_constant) for line in lines]
    return [json.loads(raw, parse_constant=bad_constant)]

def verify_files(root, spec):
    files = []
    for item in spec:
        p = safe_path(root, item["path"])
        raw = checked(p, item["sha256"], item["bytes"])
        payload = gunzip(raw) if p.suffix == ".gz" else raw
        kind = p.name.removesuffix(".gz")
        if kind.endswith((".json", ".jsonl")):
            count = len(json_rows(payload, kind.endswith(".jsonl")))
        else:
            count = None
        files.append(dict(path=item["path"], sha256=sha(raw), bytes=len(raw), rows=count))
    return files

def verify_geometry(root):
    summary = json.loads(bounded_read(root / "geometry/summary.json"))
    parts = summary["receipts_ordered"]
    names = [p["name"] for p in parts]
    require(len(names) == 4 and len(set(names)) == 4 and names == sorted(names), "geometry part order")
    require(names == [p.name for p in sorted((root / "geometry").glob("receipts-*.jsonl.gz"))],
            "geometry part set mismatch")
    digest = hashlib.sha256()
    rows = 0
    for part in parts:
        raw = checked(safe_path(root / "geometry", part["name"]), part["sha256"], part["bytes"])
        decoded = gunzip(raw)
        require(sha(decoded) == part["raw_sha256"], "geometry decoded part SHA mismatch")
        count = len(json_rows(decoded, True))
        require(count == part["rows"], "geometry decoded row count mismatch")
        digest.update(decoded)
        rows += count
    require(digest.hexdigest() == summary["raw_receipt_sha256"], "geometry joined raw SHA mismatch")
    return dict(raw_sha256=digest.hexdigest(), parts=len(parts), rows=rows)

def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, timeout=TIMEOUT).strip()

def revision(root):
    head = git(root, "rev-parse", "HEAD")
    require(git(root, "status", "--porcelain", "--untracked-files=no") == "", "tracked changes")
    ancestor = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", PIN, head],
                              timeout=TIMEOUT, capture_output=True)
    require(ancestor.returncode == 0, "source pin absent or not ancestor: " + ancestor.stderr.decode(errors="replace"))
    changes = git(root, "diff", "--name-status", "--no-renames", PIN, head)
    for line in changes.splitlines():
        status, name = line.split("\t", 1)
        require(status == "A" and name.startswith(PREFIX + "/"), f"non-report-only source delta: {line}")
    return head

UNIT = r"""
import json, sys, unittest
filename = sys.argv[1]
suite = unittest.defaultTestLoader.discover(str(__import__('pathlib').Path(filename).parent), pattern=__import__('pathlib').Path(filename).name)
r = unittest.TextTestRunner(verbosity=2).run(suite)
data = dict(total=r.testsRun, failed=len(r.failures), errors=len(r.errors)+len(r.unexpectedSuccesses),
            skipped=len(r.skipped)+len(r.expectedFailures))
data['passed'] = data['total'] - data['failed'] - data['errors'] - data['skipped']
print('ROADMAP_RESULT:'+json.dumps(data))
raise SystemExit(0 if r.wasSuccessful() else 1)
"""
PYTEST = r"""
import json, sys, pytest
class Counts:
    def pytest_terminal_summary(self, terminalreporter):
        s = terminalreporter.stats
        data = dict(total=terminalreporter._numcollected, passed=len(s.get('passed',[])),
                    failed=len(s.get('failed',[])), errors=len(s.get('error',[])),
                    skipped=sum(len(s.get(k,[])) for k in ('skipped','xfailed','xpassed','deselected')))
        print('ROADMAP_RESULT:'+json.dumps(data))
raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--basetemp',sys.argv[2],sys.argv[1]], plugins=[Counts()]))
"""
SEMANTIC = r"""
import json, sys
from pathlib import Path
from test_probe import audit
rows = [json.loads(line) for path in sys.argv[1:] for line in Path(path).read_text().splitlines() if line.strip()]
n = audit(rows)
print("ROADMAP_RESULT:"+json.dumps(dict(total=n,passed=n,failed=0,errors=0,skipped=0)))
"""
SNAPSHOT = r"""
import hashlib,json,sys
from pathlib import Path
from analyze_receipts import analyze, load
result=(json.dumps(analyze(load(Path(sys.argv[1]))),sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
if result != Path(sys.argv[2]).read_bytes():
    raise ValueError("snapshot historical reanalysis byte mismatch")
print("exact historical snapshot receipt analysis SHA256", hashlib.sha256(result).hexdigest())
"""
TDR = r"""
import gzip, hashlib, json, sys
from pathlib import Path
import audit
root, manifest_path, ledger_path = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
verified = audit.verify_inputs(root, manifest, False)
result = audit.run(root,manifest)
result["input_verification"] = verified
encoded=(json.dumps(result,indent=2,allow_nan=False)+"\n").encode()
with gzip.open(ledger_path,"rb") as f:
    original=f.read(32*1024*1024+1)
if encoded != original:
    raise ValueError("TDR raw audit replay bytes differ")
print("exact TDR raw audit SHA256",hashlib.sha256(encoded).hexdigest(),json.dumps(verified))
"""
SOURCE = r"""
from pathlib import Path
import json, sys
import torch, numpy, ziwago.organism.trainer_handoff as th
root = Path(sys.argv[1]).resolve()
if Path(th.__file__).resolve().parents[2] != root:
    raise RuntimeError('imported runtime is not requested checkout')
torch.set_num_threads(1)
print('ROADMAP_RESULT:'+json.dumps(dict(runtime_sha256=th.runtime_source_sha256(),
    python=sys.version.split()[0], torch=torch.__version__,numpy=numpy.__version__)))
"""

def env_for(root, local, tmp):
    env = os.environ.copy()
    # Caller-supplied dependency paths remain permitted, after exact project paths.
    extra = [str(Path(p).resolve()) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(map(str, [root, root / "tests", local, *extra]))
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PER_ANCHOR_RAW_RECEIPT", None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONHASHSEED="0",
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp),
               XDG_CACHE_HOME=str(tmp / "cache"), TORCH_HOME=str(tmp / "torch"))
    return env

def execute(root, local, command, *, basal=None, require_counts=None, qualification=False):
    with tempfile.TemporaryDirectory(prefix="lane-roadmap-") as work:
        tmp = Path(work)
        env = env_for(root, local, tmp)
        if basal is not None:
            path = tmp / BASAL_MEMBER
            path.write_bytes(basal)
            env["PER_ANCHOR_RAW_RECEIPT"] = str(path)
        # Native suite source checks look at actual module paths, not process cwd.
        # Keep cwd in isolated temporary space to avoid writing in the checkout.
        args = [sys.executable, "-B", *[str(arg).replace("{tmp}", str(tmp)) for arg in command]]
        try:
            pp = subprocess.run(args, cwd=tmp, env=env, text=True, errors="replace",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=TIMEOUT)
        except subprocess.TimeoutExpired as e:
            return dict(status="blocked", reason="timeout", output=str(e.stdout or "")[-16000:])
        out = pp.stdout
        markers = [line[len(MARKER):] for line in out.splitlines() if line.startswith(MARKER)]
        record = {"exit_code": pp.returncode, "output": out[-16000:]}
        if require_counts is not None or qualification:
            if len(markers) != 1:
                return dict(record,status="blocked",reason="no unique structured result (import, collection, process failure)")
            record.update(json.loads(markers[0]))
        if pp.returncode != 0:
            if "ModuleNotFoundError" in out or "ImportError" in out:
                return dict(record,status="blocked",reason="dependency or module import failure")
            return dict(record,status="failed",reason="nonzero subprocess exit")
        if require_counts is not None:
            if record["skipped"]:
                return dict(record,status="skipped",reason="one or more tests skipped or expected failures")
            if (record["passed"] != require_counts or record["total"] != require_counts
                    or record["failed"] or record["errors"]):
                return dict(record,status="failed",reason="unexpected test outcomes/count")
        if qualification and record.get("runtime_sha256") != RUNTIME:
            return dict(record,status="failed",reason="runtime SHA mismatch")
        return dict(record,status="passed")

def failure(exc):
    return dict(status="blocked", reason=f"{type(exc).__name__}: {exc}")

def run(repo, basal_archive, manifest, *, tdr_inputs=None, snapshot_archive=None):
    board = safe_path(repo, PREFIX)
    result = {"source_pin": PIN, "scope":"unit/control + archive checks only, no heavy native rerun", "suites":{}}
    try:
        result["head"] = revision(repo)
        result["source"] = execute(repo, board, ["-c",SOURCE,repo], qualification=True)
        require(result["source"]["status"]=="passed", "source qualification failed")
        actual_dirs = {p.name for p in board.iterdir() if p.is_dir() and p.name != "__pycache__"}
        require(actual_dirs == set(manifest["dirs"]), f"unexpected/missing roadmap dirs: {actual_dirs ^ set(manifest['dirs'])}")
    except Exception as exc:
        result["qualification"] = failure(exc)
        return result, False
    result["qualification"] = {"status":"passed"}
    for label, spec in manifest["dirs"].items():
        local = safe_path(board, label)
        row = {}
        result["suites"][label] = row
        basal = None
        try:
            observed_artifacts={p.relative_to(board).as_posix() for p in local.iterdir() if p.is_file() and p.suffix in (".json",".jsonl",".gz")}
            declared_artifacts={p["path"] for p in spec["artifacts"]}
            require(observed_artifacts==declared_artifacts, f"undeclared/missing receipt files: {observed_artifacts ^ declared_artifacts}")
            row["artifacts"] = {"status":"passed","files":verify_files(board,spec["artifacts"])}
            if label == "geometry":
                row["artifacts"]["joined"] = verify_geometry(board)
            if label == "per_anchor_gain":
                require(basal_archive is not None,"--basal-archive required for the exact archived fifth control")
                basal=read_exact_member(checked(basal_archive,BASAL_ARCHIVE_SHA),BASAL_MEMBER,BASAL_RAW_SIZE,BASAL_RAW_SHA)
                row["artifacts"]["basal_member"]={"sha256":sha(basal),"bytes":len(basal)}
        except Exception as exc:
            row["artifacts"] = failure(exc)
        try:
            test = safe_path(local,spec["test"])
            require(test.is_file(),f"missing exact test file: {test}")
            require({p.name for p in local.glob("test_*.py")} == {spec["test"]},
                    "undeclared/missing unit test file")
            command=["-c", UNIT if spec["engine"]=="unittest" else PYTEST, test]
            if spec["engine"]=="pytest":
                command.append("{tmp}/pytest")
            require(spec["engine"] in ("unittest","pytest"),"invalid suite engine")
            row["tests"] = execute(repo,local,command,basal=basal,require_counts=spec["count"])
        except Exception as exc:
            row["tests"] = failure(exc)
        if label == "chronology":
            if row["artifacts"]["status"] != "passed":
                row["receipt_replay"] = {"status":"blocked","reason":"artifact check unsuccessful"}
            else:
                try:
                    row["receipt_replay"] = execute(repo,local,[local/"verify_receipt.py",local/"native_receipt.json.gz"])
                except Exception as exc:
                    row["receipt_replay"] = failure(exc)
        if label == "semantic_stop":
            if row["artifacts"]["status"] != "passed":
                row["receipt_replay"] = {"status":"blocked","reason":"artifact check unsuccessful"}
            else:
                try:
                    parts=[local/f"{name}_receipts.jsonl" for name in ("training","train_eval","heldout_eval")]
                    row["receipt_replay"]=execute(repo,local,["-c",SEMANTIC,*parts],require_counts=70)
                except Exception as exc:
                    row["receipt_replay"]=failure(exc)
        if label == "snapshot_selection":
            try:
                require(row["artifacts"]["status"]=="passed","artifact check unsuccessful")
                require(snapshot_archive is not None, "--snapshot-archive required for historical reanalysis")
                checked(snapshot_archive,SNAPSHOT_ARCHIVE_SHA,SNAPSHOT_ARCHIVE_SIZE)
                row["receipt_replay"]=execute(repo,local,["-c",SNAPSHOT,snapshot_archive,local/"receipt_analysis.json"])
            except Exception as exc:
                row["receipt_replay"]=failure(exc)
        if label == "tdr_route_audit":
            try:
                require(row["artifacts"]["status"]=="passed","artifact check unsuccessful")
                require(tdr_inputs is not None, "--tdr-inputs required for historical raw audit")
                tdr_manifest=json.loads(bounded_read(local/"source_manifest.json"))
                for item in tdr_manifest:
                    p=safe_path(tdr_inputs,f"{item['kind']}/{item['rel']}")
                    checked(p,item["sha256"],item["size"])
                row["receipt_replay"]=execute(repo,local,["-c",TDR,tdr_inputs,
                                                         local/"source_manifest.json",local/"ledger.json.gz"])
            except Exception as exc:
                row["receipt_replay"]=failure(exc)
    try:
        historical = safe_path(repo,"tests/test_wave35_historical_dendritic_credit.py")
        result["historical_wave35"] = execute(repo,historical.parent,
            ["-c",PYTEST,historical,"{tmp}/pytest"],require_counts=11)
    except Exception as exc:
        result["historical_wave35"] = failure(exc)
    try:
        require(revision(repo) == result["head"], "checkout changed during verification")
        result["source_after"] = execute(repo,board,["-c",SOURCE,repo],qualification=True)
    except Exception as exc:
        result["source_after"] = failure(exc)
    try:
        selftests=Path(__file__).with_name("test_verify_roadmap.py").resolve()
        require(selftests.is_file(), "verifier self-tests missing")
        result["verifier_tests"]=execute(repo,selftests.parent,["-c",UNIT,selftests],require_counts=9)
    except Exception as exc:
        result["verifier_tests"]=failure(exc)
    checks = [result["verifier_tests"],result["historical_wave35"],result["source_after"],
              *(v for row in result["suites"].values() for v in row.values())]
    result["control_totals"] = {field:sum(row["tests"].get(field,0) for row in result["suites"].values())
                                 for field in ("total","passed","failed","errors","skipped")}
    result["control_totals"]["expected"] = sum(x["count"] for x in manifest["dirs"].values())
    result["control_totals"]["suite_outcomes"] = {
        status:[label for label,row in result["suites"].items() if row["tests"]["status"]==status]
        for status in ("passed","failed","blocked","skipped")}
    result["artifact_files_verified"] = sum(len(row["artifacts"].get("files",[]))
                                            for row in result["suites"].values())
    return result, all(check["status"]=="passed" for check in checks)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,help="checkout root; defaults to runner’s containing repository")
    parser.add_argument("--basal-archive",type=Path,help="explicit pinned public historical archive; no network access")
    parser.add_argument("--tdr-inputs",type=Path,help="prepared exact public historical TDR input directory; no network access")
    parser.add_argument("--snapshot-archive",type=Path,help="explicit pinned public historical snapshot-selection archive")
    args = parser.parse_args()
    # Manifest lives beside this reviewed runner; no autodiscovery of executables.
    manifest=json.loads(bounded_read(Path(__file__).with_name("verification_manifest.json")))
    repo = args.repo.resolve() if args.repo else Path(__file__).resolve().parents[3]
    result,ok=run(repo,args.basal_archive.resolve() if args.basal_archive else None,manifest,
                  tdr_inputs=args.tdr_inputs.resolve() if args.tdr_inputs else None,
                  snapshot_archive=args.snapshot_archive.resolve() if args.snapshot_archive else None)
    result["passed"]=ok
    print(json.dumps(result,indent=2,ensure_ascii=False))
    raise SystemExit(0 if ok else 1)

if __name__=="__main__":
    main()

