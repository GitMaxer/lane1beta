"""Actual native scoped qualifier admission, no semantic inference."""
import argparse,json
from dataclasses import asdict
from pathlib import Path
from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from tools.probes.cam_native_phase26 import independent_ppr
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions
from ziwago.research.cam_qualifier_lattice import qualifier_key,qualifier_trial,resolve_native_qualifiers
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

A=(("room","alpha"),);B=(("room","beta"),);AH=A+(("load","high"),);AL=A+(("load","low"),);C=(("room","gamma"),)
QS=(A,B,AH,AL,C)
# response index, qualifier, valid start/end, same-scope supersedes, unknown
LAYOUT=((0,0,0,None,(),False),(1,1,0,None,(),False),(1,2,10,20,(),False),
        (1,0,15,None,("r0",),False),(1,3,0,None,(),False),(2,4,0,None,(),True),
        (1,1,0,None,(),False),(2,1,30,None,(),False))

def run(seed):
    c,*_=_build_forks(seed);source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin)
    pairs=[];dec=[]
    for i,(response,scope,start,end,prior,unknown) in enumerate(LAYOUT):
        q=f"cuefam{i%10} {SPECS[i%8][0]}";a=SPECS[response][1]
        pairs.append(TokenizedDialogPair("cam_native_qualifiers",c.encode_text(q),c.encode_text(a),2.5,split="train"))
        dec.append(VersionDeclaration(f"r{i}",qualifier_key("sensor","response",QS[scope]),None if unknown else a,start,end,"caller-fixture",prior))
    manifest=training_manifest(pairs,MODULES,1,MODE);lineage=tuple((f"actual-qualifier-{i}",0) for i in range(len(pairs)))
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(
            c,train_pairs=pairs,declarations=lineage,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            t=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);index=bind_native_versions(c,pairs,tuple(dec),chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["cam-qualifiers",manifest,seed]),disposable=True)
        h=index.owner;dht=h.vsa_dht;dual=c.life.hippo;known=[0]+[x["terminal_tick"] for x in chrono]
        # Independent expected outcomes (not used to choose a native answer).
        scenarios=[((),0,0,"unknown"),((),0,2,"incomplete_context"),(A,15,2,"known"),(A,15,3,"incomplete_context"),
                   (AH,15,3,"conflict"),(AH,15,4,"known"),(A,25,4,"known"),(B,15,8,"known"),(B,30,8,"conflict"),
                   (C,0,8,"unknown"),(AL,15,8,"known"),(A,0,8,"incomplete_context"),(A,15,8,"incomplete_context"),
                   ((("room","delta"),),0,8,"unknown")]
        graph=[]
        for i in (0,1,2,3,5):
            eid=index.bindings[i].episode_id;cue=tuple(dht.episode_slot_codes[eid])
            unfiltered=dht.retrieve_multiprobe(cue,ca1_mismatch=.35,top_k=len(index.bindings))
            for q,v,k,expected_status in scenarios:
                with qualifier_trial(index,"sensor","response",q,valid_at=v,known_at=known[k],disposable=True) as (d,receipts):
                    direct=dht.retrieve_multiprobe(cue,ca1_mismatch=.35,top_k=3)
                    ppr=dht.ppr_associative_recall(query_slot_codes=cue,top_k=5,_query_retrieval=direct)
                assert d["status"]==expected_status,(q,v,k,d)
                allow=set(d["allowed_ids"]);assert not allow or d["status"]=="known"
                expect=[(e,s,h) for e,s,h in zip(unfiltered["top_episode_ids"],unfiltered["top_scores"],unfiltered["top_shard_hits"],strict=True) if e in allow][:3]
                assert expect==list(zip(direct["top_episode_ids"],direct["top_scores"],direct["top_shard_hits"],strict=True))
                assert independent_ppr(dht.ppr_adj,zip(direct["top_episode_ids"],direct["top_scores"]),allow)==list(zip(ppr["ranked_episode_ids"],ppr["ranked_scores"],strict=True))
                assert not ppr["concept_chain"] and len(receipts)==2 and all(e in allow for e in ppr["multi_hop_chain_ids"])
                graph.append(dict(cue=eid,query=q,valid=v,known=known[k],known_index=k,expected=expected_status,decision=d,direct=direct,ppr=ppr,receipts=receipts,unfiltered=unfiltered))
        assert _identity(c)==anchor
        language=[]
        for i in (0,1,3):
            eid=index.bindings[i].episode_id;ep=next(e for e in h.episodes if e[5]["dht_episode_id"]==eid);cue=ep[5]["query"].clone()
            with c.evaluation_context(strict_content=True):
                for _ in range(8):
                    before=int(c.chemistry.tick);c.life.tick(c,cue.clone(),token_event=True);out=c.life._last_hippo
                    assert out is not None and int(c.chemistry.tick)==before+1
                    raw,_,_=dual.language_evidence(out,cue,[],return_diagnostics=True)
                    for q,v,k,expected_status in scenarios:
                        with qualifier_trial(index,"sensor","response",q,valid_at=v,known_at=known[k],disposable=True) as (d,receipts):
                            votes,status,diag=dual.language_evidence(out,cue,[],return_diagnostics=True)
                        assert d["status"]==expected_status and all(x<=raw.get(y,0)+1e-12 for y,x in votes.items())
                        assert all(set(r["after"])<=set(d["allowed_ids"]) for r in receipts)
                        language.append(dict(source=eid,tick=before+1,query=q,valid=v,known=known[k],known_index=k,expected=expected_status,
                            decision=d,raw_votes=raw,votes=votes,status=status,diagnostics=diag,receipts=receipts))
            assert _identity(c)==anchor
        # A known historical answer remains historically known but no longer
        # has any eligible resident physical episode after actual eviction.
        edges={int(i):{int(j):float(w) for j,w in ns.items()} for i,ns in dht.ppr_adj.items()}
        old=index.bindings[0];prior=resolve_native_qualifiers(index,"sensor","response",A,valid_at=0,known_at=known[1])
        dht._evict_episode(old.episode_id)
        after=resolve_native_qualifiers(index,"sensor","response",A,valid_at=0,known_at=known[1])
        assert prior["status"]=="known" and after["status"]=="known_not_resident" and not after["allowed_ids"]
        return dict(seed=seed,source_sha256=source,training_ticks=int(c.chemistry.tick),stored=len(chrono),versions=[dict(asdict(b.record),episode_id=b.episode_id) for b in index.bindings],
                    graph=graph,language=language,resident_edges=edges,eviction=dict(before=prior,after=after),initial_restored=True)
    finally:c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[503,509,521]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[]
    for s in a.seeds:
        r=run(s);rows.append(r);print(s,len(r["graph"]),len(r["language"]),sum(bool(x["votes"]) for x in r["language"]),flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_EXPLICIT_QUALIFIERS",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
