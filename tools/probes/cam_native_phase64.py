"""Actual bitemporal correction hazards as native evidence ranking prior."""
import argparse,json
from dataclasses import asdict
from pathlib import Path
from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_chronology import dht_chronology_trial
from ziwago.research.cam_context import FactKey,VersionLedger
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions
from ziwago.research.cam_relation_prior import plan_relation_prior,relation_prior_trial,relation_hazards
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

MODES=("native","fixed","hazard","hazard_soft","hazard_anchor")
def run(seed):
    c,*_=_build_forks(seed);source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin)
    keys=tuple(FactKey(e,r,"caller-explicit-context") for e,r in (("slow-a","stable"),("slow-b","stable"),("fast-a","volatile"),
        ("fast-b","volatile"),("conflict","conflict"),("unknown","unknown")))
    # Each tuple is key slot, actual response choice, superseded record
    # index (or None), declared validity interval, explicit unknown.
    layout=((0,0,None,0,None,False),(0,0,None,0,None,False),(1,1,None,0,None,False),(1,1,None,0,None,False),
        (2,2,None,0,None,False),(3,3,None,0,None,False),(2,4,4,0,None,False),(3,5,5,0,None,False),
        (2,6,6,0,None,False),(3,7,7,0,None,False),(2,0,8,0,None,False),(3,1,9,0,None,False),
        (2,0,None,0,None,False),(3,1,None,0,None,False),(4,2,None,0,None,False),(4,3,None,10,20,False),
        (5,4,None,0,None,True))
    pairs=[];declarations=[]
    for i,(k,response,prev,start,end,unknown) in enumerate(layout):
        q=f"cuefam{i%10} {SPECS[i%8][0]}";a=SPECS[response][1]
        pairs.append(TokenizedDialogPair("cam_native_relation_prior",c.encode_text(q),c.encode_text(a),2.5,split="train"))
        declarations.append(VersionDeclaration(f"r{i}",keys[k],None if unknown else a,start,end,"caller-fixture",() if prev is None else (f"r{prev}",)))
    lineage=tuple((f"actual-acquisition-{i}",0) for i in range(len(pairs)))
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(
            c,train_pairs=pairs,declarations=lineage,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono,dht_chronology_trial(
            c,mode="provenance_only",anchor_sha256=init,source_sha256=source,disposable=True) as dhtrows:
            training=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);h=c.life.hippo.episodic;dht=h.vsa_dht;ns=data_sha256(["actual-relation-prior",seed,manifest])
        index=bind_native_versions(c,pairs,tuple(declarations),chrono,anchor_sha256=anchor,source_sha256=source,namespace=ns,disposable=True)
        scenarios=((0,chrono[-1]["terminal_tick"]),(15,chrono[-1]["terminal_tick"]),(25,chrono[-1]["terminal_tick"]),(0,chrono[7]["terminal_tick"]),(0,0))
        graph=[];plans={}
        seed_sets=[(b.episode_id,) for b in index.bindings]
        multis=(index.bindings[0].episode_id,index.bindings[2].episode_id,index.bindings[10].episode_id,index.bindings[11].episode_id)
        seed_sets.append(multis)
        for valid,known in scenarios:
            truncated=VersionLedger(tuple(r for r in index.ledger.records if r.acquired_at<=known))
            assert relation_hazards(index.ledger,known)==relation_hazards(truncated,known)
            for seeds in seed_sets:
                for budget in (2,4):
                    p={m:plan_relation_prior(index,keys,valid_at=valid,known_at=known,seeds=seeds,budget=budget,mode=m,disposable=True) for m in MODES}
                    assert len({(x.allowed,x.native_scores) for x in p.values()})==1
                    graph.append(dict(seeds=seeds,valid=valid,known=known,budget=budget,plans={m:asdict(x) for m,x in p.items()}))
                    if budget==4 and seeds in (multis, (index.bindings[0].episode_id,), (index.bindings[10].episode_id,)):
                        plans[seeds,valid,known]=p
        assert _identity(c)==anchor
        language=[];dual=c.life.hippo
        for binding in (index.bindings[0],index.bindings[10]):
            eid=binding.episode_id;episode=next(e for e in h.episodes if e[5]["dht_episode_id"]==eid)
            q=episode[5]["query"].clone()
            with c.evaluation_context(strict_content=True):
                for _ in range(12):
                    tick=int(c.chemistry.tick);c.life.tick(c,q.clone(),token_event=True);out=c.life._last_hippo
                    assert int(c.chemistry.tick)==tick+1 and out is not None
                    raw,_,_=dual.language_evidence(out,q,[],return_diagnostics=True)
                    for valid,known in scenarios:
                        p=plans[multis,valid,known];arms={}
                        for mode in MODES:
                            with relation_prior_trial(index,p[mode],disposable=True) as rows:
                                votes,status,diag=dual.language_evidence(out,q,[],return_diagnostics=True)
                            assert all(v<=raw.get(t,0)+1e-12 for t,v in votes.items())
                            arms[mode]=dict(votes=votes,status=status,receipts=rows,diagnostics=diag)
                        for mode in ("native","hazard","hazard_soft"):
                            with relation_prior_trial(index,p[mode],observed=True,disposable=True) as rows:
                                votes,status,diag=dual.language_evidence(out,q,[],return_diagnostics=True)
                            assert all(v<=raw.get(t,0)+1e-12 for t,v in votes.items())
                            arms["observed_"+mode]=dict(votes=votes,status=status,receipts=rows,diagnostics=diag)
                        language.append(dict(source_id=eid,tick=tick+1,seeds=multis,valid=valid,known=known,raw_votes=raw,plans={m:asdict(x) for m,x in p.items()},arms=arms))
            assert _identity(c)==anchor
        # A true native eviction must invalidate earlier exact plan.
        prior=plans[multis,scenarios[0][0],scenarios[0][1]]["hazard"];dht._evict_episode(index.bindings[0].episode_id)
        try:
            with relation_prior_trial(index,prior,disposable=True):pass
        except ValueError:stale_rejected=True
        else:raise RuntimeError("Stale actual native prior plan admitted")
        return dict(seed=seed,source_sha256=source,actual_training_ticks=int(c.chemistry.tick),stored=len(chrono),
            versions=[dict(asdict(b.record),episode_id=b.episode_id) for b in index.bindings],graph=graph,language=language,stale_rejected=stale_rejected,initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[435,437,441]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[]
    for s in a.seeds:
        r=run(s);rows.append(r);print(s,len(r["graph"]),len(r["language"]),flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_CAUSAL_RELATION_PRIOR",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
