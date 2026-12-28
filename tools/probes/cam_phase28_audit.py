"""Audit typed next-hop and longer horizon on split fixture seeds."""
import argparse,json,statistics
from pathlib import Path
from tools.probes.cam_native_phase28 import reference_ppr

def audit(fixtures,evictions):
    split_map={};overall=dict(fixtures=len(fixtures),edges=0,queries=0,zero_exact=0,pure_witnessed_paths=0,terminal_self_only=0)
    for r in fixtures:
        edges=dict(r["edges"]);adj={int(i):{int(j):w for j,w in v.items()} for i,v in r["adjacency"].items()}
        assert len(edges)==6
        overall["edges"]+=len(edges)
        native={(x["seed_episode_id"],x["horizon"]):x["actual"] for x in r["rows"] if x["arm"]=="native"}
        split=split_map.setdefault(r["split"],{})
        for x in r["rows"]:
            i=x["seed_episode_id"];hor=x["horizon"];mode=x["arm"];actual=x["actual"];expected=edges.get(i)
            assert x["expected_next"]==expected
            mix=0. if x["mix"] is None else x["mix"]
            vals=reference_ppr(adj,edges,i,mix,hor)
            assert vals==list(zip(actual["ranked_episode_ids"],actual["ranked_scores"],strict=True))
            if mode=="zero":
                assert actual==native[(i,hor)]
                overall["zero_exact"]+=1
            if mode=="temporal":
                chain=actual["multi_hop_chain_ids"]
                assert all(edges.get(a)==b for a,b in zip(chain,chain[1:]))
                overall["pure_witnessed_paths"]+=int(bool(chain))
                if expected is None:
                    assert actual["ranked_episode_ids"]==[i]
                    overall["terminal_self_only"]+=1
            overall["queries"]+=1
            d=split.setdefault(str(hor),{}).setdefault(mode,dict(cases=0,top1=0,top3=0,rr=[],native_overlap=[]))
            d["native_overlap"].append(len(set(actual["ranked_episode_ids"])&set(native[(i,hor)]["ranked_episode_ids"]))/max(1,len(native[(i,hor)]["ranked_episode_ids"])))
            if expected is not None:
                d["cases"]+=1;ids=actual["ranked_episode_ids"]
                d["top1"]+=int(ids[0]==expected);d["top3"]+=int(expected in ids)
                d["rr"].append(1/(ids.index(expected)+1) if expected in ids else 0.)
    for split in split_map.values():
        for h in split.values():
            for d in h.values():
                d["mrr"]=statistics.mean(d.pop("rr"));d["native_top3_overlap"]=statistics.mean(d["native_overlap"])
    for ev in evictions:
        assert not ev["edges"]
        assert all(x["actual"]["ranked_episode_ids"]==[x["seed_episode_id"]] for x in ev["rows"] if x["arm"]=="temporal")
    return dict(status="AUDITED_NATIVE_TYPED_SUCCESSOR",source_sha256=fixtures[0]["source_sha256"],
                overall=overall,splits=split_map,eviction_controls=len(evictions),release_permitted=False,G3_tested=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inputs",nargs="+",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--merged",type=Path,required=True)
    a=p.parse_args();rows=[];ev=[]
    for f in a.inputs:
        x=json.loads(f.read_text());rows.extend(x["fixtures"]);ev.append(x["eviction"])
    assert len({x["source_sha256"] for x in rows})==1
    result=audit(rows,ev)
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    with a.merged.open("x") as f:json.dump(dict(status="NATIVE_DHT_TYPED_SUCCESSOR_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,evictions=ev,release_permitted=False,G3_tested=False),f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
