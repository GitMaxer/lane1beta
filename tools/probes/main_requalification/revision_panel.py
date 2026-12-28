"""V21 native append and detached ancestry, not active vote filtering."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from .native_revision import NativeRevisionJournal, owner_sha256, append_native_revision
from .version_ancestry import observe_version_ancestry


def run_seed(seed, families=8):
    owner = DualHippocampus(HippocampusCfg(n_ec=32, n_dg=96, n_ca3=64),
                            input_dim=64, seed=seed)
    h = owner.episodic
    g = torch.Generator().manual_seed(seed)
    fixtures = []
    journal = NativeRevisionJournal()
    writes, reads, expected = [], [], {}
    for i in range(families):
        ec = torch.randn(1, 32, generator=g)
        q = (torch.rand(64, generator=g) > .5).float()
        dg = h.dg_code(ec, track_usage=False)
        h.reset_ca3_sequence()
        h.ca3_store(q)
        h.ca3_store(q)
        fixtures.append((ec, q, dg, (f"entity-{i}", "relation", "scope")))

    def create(f, version, *, conflict=False):
        nonlocal journal
        ec, q, dg, key = fixtures[f]
        token = 100 + f * 4 + (0 if f % 2 == 0 and version == 2 else version)
        source = hashlib.sha256(f"{seed}:{f}:{version}".encode()).hexdigest()
        version_id = f"{f}:v{version}"
        valid = 1 if f % 2 and version == 2 else version
        journal, receipt = append_native_revision(
            owner, journal, expected_journal_sha256=journal.sha256(),
            expected_owner_sha256=owner_sha256(owner), semantic_key=key,
            version_id=version_id, valid_from=valid, valid_to=None,
            recorded_at=version+1,
            supersedes=None if not version or conflict else f"{f}:v{version-1}",
            ec=ec, dg=dg, ca3=q[None], context=torch.zeros(32),
            language_payload={"query":q, "target_ids":[token],
                              "query_ca3_prediction":q, "key":version_id},
            chronology={"source_sha256":source,"trajectory_id":"observation",
                        "step":0,"tick":version*families+f,"previous_tick":None})
        expected[f, version] = receipt["native_episode_id"], token
        writes.append({"seed":seed, "family":f, "revision":version, **receipt})

    def examine(f, world, known, version):
        ec, q, dg, key = fixtures[f]
        rec = SimpleNamespace(**owner.verify(ec, dg=dg, ca3=q[None]))
        result = observe_version_ancestry(owner, journal, rec, q, [],
                                          semantic_key=key, valid_at=world, known_at=known)
        eid, token = (None, None) if version is None else expected[f, version]
        selected = result["route"]["selected_episode_id"]
        if selected is not None and selected != eid:
            raise RuntimeError("wrong detached version selected")
        if result["selected_support_tokens"] and result["selected_support_tokens"] != (token,):
            raise RuntimeError("wrong native token ancestry")
        reads.append({"seed":seed,"family":f,"world":world,"known":known,
                      "expected_id":eid,"expected_token":token,**result})

    for v in range(3):
        for f in range(families):
            create(f, v)
        for f in range(families):
            examine(f,3,v+1,v)
            examine(f,0,v+1,0)
            examine(f,3,v,None if v == 0 else v-1)
            examine(f,1,v+1,2 if v == 2 and f % 2 else min(v,1))
            examine(f,3,0,None)
    create(0,3,conflict=True)
    examine(0,3,4,None)
    journal.validate_owner(owner)
    return writes, reads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error("unique seeds required")
    torch.set_num_threads(1)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    writes, reads = [], []
    for seed in a.seeds:
        w,r = run_seed(seed)
        writes.extend(w); reads.extend(r)
        print(seed,len(w),len(r),flush=True)
    for name,rows in [("writes",writes),("reads",reads)]:
        with (a.output_dir/f"{name}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row,allow_nan=False)+"\n")
    known = [r for r in reads if r["expected_id"] is not None]
    unknown = [r for r in reads if r["expected_id"] is None]
    summary = dict(seeds=a.seeds,writes=len(writes),queries=len(reads),known=len(known),
        expected_native_positive=sum(r["expected_id"] in r["baseline_positive_ids"] for r in known),
        selected_expected=sum(r["route"]["selected_episode_id"] == r["expected_id"] for r in known),
        selected_has_support=sum(r["expected_token"] in r["selected_support_tokens"] for r in known),
        selected_max_support=sum(r["expected_token"] in r["selected_max_tokens"] for r in known),
        unknown_contested=len(unknown),unknown_abstained=sum(r["route"]["selected_episode_id"] is None for r in unknown),
        native_votes_unchanged=len(reads),release_permitted=False)
    (a.output_dir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    main()
