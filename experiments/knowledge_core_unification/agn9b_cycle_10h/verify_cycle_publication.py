"""Verify the frozen publication, manifests and declared accounting.

Run in a complete checkout of the exact cycle publication commit:
  python experiments/knowledge_core_unification/agn9b_cycle_10h/verify_cycle_publication.py
--local-release-root is only for independently comparing staging bytes with
Git object identities, not required for normal repository reproduction.
The unit and native receipt verifiers remain separate tests of the results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PREFIX = "experiments/knowledge_core_unification"
FINAL = f"{PREFIX}/agn9b_cycle_10h"
BASE = "d743200828d9a262693559d1b880e490ec82e5be"
NATIVE = "9358e3951e07ea2ecfe53f6776d7373780f39ed5"

def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])

def verify(repo, index, commit, local=None, require_final=True):
    assert git(repo, "rev-parse", f"{commit}:ziwago").decode().strip() == NATIVE
    dirs = [(f"{PREFIX}/{s['directory']}", s["release"]) for s in index["stages"]]
    if require_final:
        dirs.append((FINAL, "final"))
    expected = set()
    rows = []
    for path, stage in dirs:
        tree = git(repo, "ls-tree", "-r", "-z", commit, "--", path)
        objects = {}
        for record in tree.split(b"\0"):
            if not record: continue
            meta, name = record.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            assert mode in ("100644", "100755") and kind == "blob"
            full = name.decode()
            assert full.startswith(path + "/")
            objects[full[len(path)+1:]] = oid
        assert "SHA256SUMS" in objects, path
        def content(name):
            if local:
                f = local / ("release_" + stage) / name
            else:
                f = repo / path / name
            if f.is_file():
                data = f.read_bytes()
            else:
                # A non-checked-out commit can still be verified from Git.
                data = git(repo,"show",f"{commit}:{path}/{name}")
            assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest() == objects[name], (path,name)
            return data
        manifests = {}
        for line in content("SHA256SUMS").decode().splitlines():
            sha, name = line.split(maxsplit=1)
            name = name.removeprefix("*").removeprefix("./")
            assert name not in manifests and name in objects and name != "SHA256SUMS", (path,name)
            manifests[name] = sha
        assert set(manifests) == set(objects)-{"SHA256SUMS"}, path
        for name, sha in manifests.items():
            assert hashlib.sha256(content(name)).hexdigest() == sha, (path,name)
        expected.update(f"{path}/{name}" for name in objects)
        rows.append({"directory":path,"files":len(objects)})
    delta = git(repo, "diff", "--name-status", BASE, commit).decode().splitlines()
    actual=set()
    for line in delta:
        mode, filename = line.split("\t", 1)
        assert mode == "A", line
        actual.add(filename)
    assert actual == expected, {"unexpected":sorted(actual-expected),"missing":sorted(expected-actual)}
    counts = index["stages"]
    assert sum(x["actual_ticks"] for x in counts) == index["actual_ticks"]
    assert sum(x["cpu_ticks"] for x in counts) == index["cpu_ticks"]
    assert sum(x["gpu_ticks"] for x in counts) == index["gpu_ticks"]
    assert index["actual_ticks"] == index["cpu_ticks"] + index["gpu_ticks"]
    assert index["replay_diagnostic_ticks"] <= index["cpu_ticks"]
    return {"commit":git(repo,"rev-parse",commit).decode().strip(),"native_tree":NATIVE,
            "added_files":len(expected),"manifest_verified":True,"accounting_verified":True,
            "stages":rows}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repo",type=Path,default=Path.cwd())
    ap.add_argument("--commit",default="HEAD")
    ap.add_argument("--index",type=Path)
    ap.add_argument("--local-release-root",type=Path)
    ap.add_argument("--pre-summary",action="store_true")
    args=ap.parse_args()
    idx=args.index or args.repo / FINAL / "AGGREGATE.json"
    d=json.loads(idx.read_text())
    print(json.dumps(verify(args.repo,d,args.commit,args.local_release_root,not args.pre_summary),indent=2))
if __name__=="__main__":main()
