"""Read-only shadow analysis of pinned actual LV consumer receipts.

No new native ticks or vote inference. Source-prefix subset exact; archived
token votes are aggregate maxima, so partial-source vote mass is bounded, not
reconstructed. Compare naive and graph-closed receipt sets.
"""
import argparse,gzip,hashlib,json
from pathlib import Path

def analyze(root):
    assert root["status"]=="ACTUAL_NATIVE_BITEMPORAL_CONTEXT_CLOSURE"
    total={};samples=[]
    names=("comparisons","observed_ids","orphan_ids","retained_ids","removed_ids","original_empty","shadow_empty","new_empty",
        "original_positive","guaranteed_positive","possible_positive","unchanged_comparisons","original_vote_mass","guaranteed_vote_mass","possible_vote_mass")
    for fixture in root["fixtures"]:
        data={m:{k:0 for k in names} for m in ("naive","closed")}
        controls=fixture["eviction"];p=controls["plan"]
        assert controls["stale_rejected"] and controls["root"] in p["blocked"] and controls["child"] in p["blocked"] and controls["child"] not in p["selected"]
        for g in fixture["language"]:
            p=g["plan"];requirements={i:tuple(path[:k]) for path in p["paths"] for k,i in enumerate(path)}
            assert len(requirements)==sum(map(len,p["paths"]))
            for mode in data:
                receipts=[rec for rec in g[mode+"_receipts"] if rec["kind"]=="language"]
                # Each actual consumer comparison records at most one source
                # filter; absence is a no-recall receipt, not a missing path.
                assert len(receipts)<=1
                observed=receipts[0]["after"] if receipts else []
                observed_set=set(observed);assert len(observed_set)==len(observed) and observed_set<=set(requirements)
                allowed=set(p["selected"] if mode=="closed" else g["naive"]);assert observed_set<=allowed
                retained=[i for i in observed if set(requirements[i])<=observed_set]
                removed=observed_set-set(retained)
                assert all(not set(requirements[i])<=observed_set for i in removed)
                assert all(set(requirements[i])<=set(retained) for i in retained)
                v=g[mode+"_votes"];mass=sum(v.values());assert all(x>0 for x in v.values())
                if not observed:assert not v
                complete=not removed;has_source=bool(retained);positive=bool(v)
                d=data[mode];d["comparisons"]+=1;d["observed_ids"]+=len(observed);d["orphan_ids"]+=len(removed);d["retained_ids"]+=len(retained);d["removed_ids"]+=len(removed)
                d["original_empty"]+=not observed;d["shadow_empty"]+=not retained;d["new_empty"]+=bool(observed) and not retained
                d["original_positive"]+=positive;d["guaranteed_positive"]+=positive and complete;d["possible_positive"]+=positive and has_source
                d["unchanged_comparisons"]+=complete;d["original_vote_mass"]+=mass
                d["guaranteed_vote_mass"]+=mass if complete else 0.;d["possible_vote_mass"]+=mass if has_source else 0.
        samples.append(dict(seed=fixture["seed"],shadow=data,stale_rejected=controls["stale_rejected"],root_eviction_blocks_child=True))
        for mode,d in data.items():
            dest=total.setdefault(mode,{k:0 for k in names})
            for k,v in d.items():dest[k]+=v
    for mode,d in total.items():
        assert d["observed_ids"]==d["retained_ids"]+d["removed_ids"] and d["orphan_ids"]==d["removed_ids"]
        assert d["guaranteed_positive"]<=d["possible_positive"]<=d["original_positive"]
        assert d["guaranteed_vote_mass"]<=d["possible_vote_mass"]<=d["original_vote_mass"]+1e-12
        d["shadow_orphans"]=0
        d["source_coverage"]=d["retained_ids"]/d["observed_ids"] if d["observed_ids"] else None
    return dict(status="OFFLINE_PINNED_LV_SHADOW_PREFIX_AUDIT",source_sha256=root["fixtures"][0]["source_sha256"],
        new_native_ticks=0,vote_mass_is_interval_not_reconstructed=True,samples=samples,totals=total, release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=analyze(json.load(gzip.open(a.input,"rt")));res["archive_sha256"]=hashlib.sha256(a.input.read_bytes()).hexdigest()
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res["totals"],indent=2))
if __name__=="__main__":main()
