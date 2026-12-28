"""Recompute bitemporal eligibility independently of VersionLedger and native scope."""
import argparse,json
from collections import Counter
from pathlib import Path


def audit(fixtures):
    totals=Counter();by_k={str(k):Counter() for k in (1,3)};seed_rows=[]
    all_stable=set();all_addresses=set()
    for f in fixtures:
        bindings=f["bindings"];records={b["record"]["record_id"]:b for b in bindings}
        assert len(bindings)==8
        all_stable.update(b["stable_fact_id"] for b in bindings)
        all_addresses.update(b["address_id"] for b in bindings)
        assert len({b["address_id"] for b in bindings})==8
        for b,r in zip(bindings,f["chronology"],strict=True):
            assert b["record"]["acquired_at"]==r["terminal_tick"]
            assert b["chronology"]==r["chronology"] and r["stored"]
        local=Counter();distinct=set()
        for row in f["rows"]:
            k=row["key"];key_name=("neurons","basal")[k];valid_at=row["valid_at"];known_at=row["known_at"]
            seen={i:b for i,b in records.items() if b["record"]["key"]["entity"]==key_name and b["record"]["acquired_at"]<=known_at}
            relevant={i:b for i,b in seen.items() if b["record"]["valid_from"]<=valid_at and
                        (b["record"]["valid_until"] is None or valid_at<b["record"]["valid_until"])}
            suppressed=set()
            for b in relevant.values():
                stack=list(b["record"]["supersedes"])
                while stack:
                    i=stack.pop()
                    if i not in suppressed:
                        suppressed.add(i);stack.extend(seen[i]["record"]["supersedes"])
            active={i:b for i,b in relevant.items() if i not in suppressed}
            vals={b["record"]["value"] for b in active.values()}
            status="unknown" if not vals or vals=={None} else "known" if len(vals)==1 else "conflict"
            assert row["truth"]["status"]==status
            assert tuple(row["truth"]["supporting_records"])==tuple(sorted(active))
            allowed={b["episode_id"] for b in active.values()} if status=="known" else set()
            assert set(row["eligibility"]["allowed_ids"])==allowed
            n,p,allr=row["native"],row["prefiltered"],row["native_all"]
            assert n["inspected_records"]==p["inspected_records"]==allr["inspected_records"]
            assert n["n_probes_used"]==p["n_probes_used"]==allr["n_probes_used"]
            expected=[i for i in n["top_episode_ids"] if i in allowed]
            assert expected==row["postfiltered"]
            full=[(i,s,h) for i,s,h in zip(allr["top_episode_ids"],allr["top_scores"],allr["top_shard_hits"],strict=True) if i in allowed][:row["top_k"]]
            assert full==list(zip(p["top_episode_ids"],p["top_scores"],p["top_shard_hits"],strict=True))
            assert all(i in allowed for i in p["top_episode_ids"])
            distinct.add((k,row["source_cue"],status,tuple(sorted(active)),row["top_k"]))
            counts=Counter(queries=1,**{status:1},raw_candidate_violation=int(any(i not in allowed for i in n["top_episode_ids"])),
                pre_candidate_violation=int(any(i not in allowed for i in p["top_episode_ids"])),
                known_native_top1=int(status=="known" and bool(n["top_episode_ids"]) and n["top_episode_ids"][0] in allowed),
                known_post_hit=int(status=="known" and bool(expected)),known_pre_hit=int(status=="known" and bool(p["top_episode_ids"])),
                known_missing_native_candidates=int(status=="known" and not bool(p["top_episode_ids"])),
                unknown_conflict_raw_nonempty=int(status!="known" and bool(n["top_episode_ids"])),
                unknown_conflict_pre_nonempty=int(status!="known" and bool(p["top_episode_ids"])))
            totals.update(counts);local.update(counts);by_k[str(row["top_k"])].update(counts)
        assert f["eviction"]["before"]["status"]=="known" and f["eviction"]["after"]["status"]=="known_not_resident"
        assert not f["eviction"]["result"]["top_episode_ids"]
        seed_rows.append(dict(seed=f["seed"],distinct_key_cue_status_support_topk=len(distinct),counts=dict(local)))
    assert len(all_stable)==6 and len(all_addresses)==24
    return dict(status="AUDITED_NATIVE_DHT_VERSION",source_sha256=fixtures[0]["source_sha256"],
        stable_fact_ids=len(all_stable),attested_version_addresses=len(all_addresses),totals=dict(totals),
        by_top_k={k:dict(v) for k,v in by_k.items()},seeds=seed_rows,actual_eviction_cases=len(fixtures),G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();rows=json.loads(a.input.read_text())["fixtures"]
    result=audit(rows)
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
