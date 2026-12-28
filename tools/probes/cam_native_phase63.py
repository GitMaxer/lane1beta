"""Actual native language evidence prefix completeness within closed context plans."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_chronology import dht_chronology_trial
from ziwago.research.cam_dht_successor import bind_temporal_index
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions,resolve_native_eligibility,_native_version_scope
from ziwago.research.cam_native_context_closure import plan_context_closure,context_closure_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def plain(p):
    return {k:v for k,v in vars(p).items() if k not in ("index","owner")}

def run(seed):
    c,*_=_build_forks(seed);source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin)
    spec=[(f"cuefam{i%10} {SPECS[i%8][0]}",SPECS[(i+3)%8][1]) for i in range(16)]
    # Extra independently acquired competing claim active only within [10,20).
    spec.append(("cuefam9 basal predictions","quux"))
    keys=[FactKey(f"fixture-event-{i}","response","explicit-context") for i in range(16)]
    dec=tuple(VersionDeclaration(f"r{i}",keys[i] if i<16 else keys[0],a,0 if i<16 else 10,None if i<16 else 20,"caller-fixture")
        for i,(q,a) in enumerate(spec))
    pairs=[TokenizedDialogPair("cam_native_context_closure",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a in spec]
    lineage=tuple((f"actual-path-{i%4}",i//4) if i<16 else ("independent-competing-claim",0) for i in range(17))
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(
            c,train_pairs=pairs,declarations=lineage,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono,dht_chronology_trial(
            c,mode="provenance_only",anchor_sha256=init,source_sha256=source,disposable=True) as dhtrows:
            training=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);h=c.life.hippo.episodic;dht=h.vsa_dht;ns=data_sha256(["actual-context",seed,manifest])
        temporal=bind_temporal_index(h,dhtrows,namespace=ns,disposable=True)
        version=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=ns,disposable=True)
        assert len(temporal.edges)==12 and len(temporal.address_pairs)==17
        scenarios=[(0,chrono[-1]["terminal_tick"]),(15,chrono[-1]["terminal_tick"]),(25,chrono[-1]["terminal_tick"]),(0,chrono[7]["terminal_tick"]),(0,0)]
        graph=[];plans={}
        for valid,known in scenarios:
            decisions=[resolve_native_eligibility(version,k,valid_at=valid,known_at=known) for k in keys]
            allowed=tuple(sorted({i for d in decisions for i in d["allowed_ids"]}))
            for seed_id in (version.bindings[0].episode_id,version.bindings[1].episode_id,version.bindings[8].episode_id,version.bindings[9].episode_id):
                for budget in (4,):
                    p=plan_context_closure(temporal,seed_episode_ids=(seed_id,),budget=budget,metadata_allowed=allowed,disposable=True)
                    naive=tuple(i for i,s in p.native_scores[:budget])
                    with context_closure_trial(p,disposable=True) as closed_receipts:
                        closed=dht.ppr_associative_recall(seed_episode_ids=[seed_id],top_k=budget)
                    with _native_version_scope(version,dict(status="naive",allowed_ids=naive),disposable=True) as (_,naive_receipts):
                        raw=dht.ppr_associative_recall(seed_episode_ids=[seed_id],top_k=budget)
                    assert set(closed["ranked_episode_ids"])<=set(p.selected) and set(raw["ranked_episode_ids"])<=set(naive)
                    graph.append(dict(valid=valid,known=known,seed_id=seed_id,budget=budget,decision=decisions,plan=plain(p),naive=naive,
                        native_closed=closed,native_naive=raw,closed_receipts=closed_receipts,naive_receipts=naive_receipts))
                    plans[(seed_id,valid,known)]=(p,naive)
        assert _identity(c)==anchor
        language=[];dual=c.life.hippo
        for binding in (version.bindings[0],version.bindings[1],version.bindings[8],version.bindings[9]):
            eid=binding.episode_id;episode=next(e for e in h.episodes if e[5]["dht_episode_id"]==eid)
            q=episode[5]["query"].clone()
            with c.evaluation_context(strict_content=True):
                for _ in range(16):
                    clock=int(c.chemistry.tick);c.life.tick(c,q.clone(),token_event=True);out=c.life._last_hippo
                    assert int(c.chemistry.tick)==clock+1 and out is not None
                    raw,status,_=dual.language_evidence(out,q,[],return_diagnostics=True)
                    for valid,known in scenarios:
                        p,naive=plans[(eid,valid,known)]
                        with context_closure_trial(p,disposable=True) as cr:
                            result,rs,rd=dual.language_evidence(out,q,[],return_diagnostics=True)
                        with _native_version_scope(version,dict(status="naive",allowed_ids=naive),disposable=True) as (_,nr):
                            other,os,od=dual.language_evidence(out,q,[],return_diagnostics=True)
                        with context_closure_trial(p,require_observed_prefix=True,disposable=True) as sr:
                            strict,ss,sd=dual.language_evidence(out,q,[],return_diagnostics=True)
                        with context_closure_trial(p,observed_replan=True,disposable=True) as rr:
                            replanned,rrs,rrd=dual.language_evidence(out,q,[],return_diagnostics=True)
                        assert all(v<=raw.get(t,0)+1e-12 for t,v in replanned.items())
                        assert all(v<=raw.get(t,0)+1e-12 for t,v in result.items()) and all(v<=raw.get(t,0)+1e-12 for t,v in other.items())
                        assert all(v<=result.get(t,0)+1e-12 for t,v in strict.items())
                        language.append(dict(seed_id=eid,tick=clock+1,valid=valid,known=known,plan=plain(p),naive=naive,
                            raw_votes=raw,closed_votes=result,naive_votes=other,strict_votes=strict,replanned_votes=replanned,
                            closed_diagnostics=rd,naive_diagnostics=od,strict_diagnostics=sd,replanned_diagnostics=rrd,statuses=dict(raw=status,closed=rs,naive=os,strict=ss,replanned=rrs),
                            closed_receipts=cr,naive_receipts=nr,strict_receipts=sr,replanned_receipts=rr))
            assert _identity(c)==anchor
        # True native DHT eviction after all matched read-only queries. A
        # retained descendant must not silently become root of a new path.
        root=version.bindings[0].episode_id;child=version.bindings[8].episode_id
        stale=plans[(child,0,chrono[-1]["terminal_tick"])][0]
        dht._evict_episode(root)
        decisions=[resolve_native_eligibility(version,k,valid_at=0,known_at=chrono[-1]["terminal_tick"]) for k in keys]
        allowed=tuple(sorted({i for d in decisions for i in d["allowed_ids"]}))
        ev=plan_context_closure(temporal,seed_episode_ids=(child,),budget=8,metadata_allowed=allowed,disposable=True)
        assert root in ev.blocked and child in ev.blocked and child not in ev.selected
        try:
            with context_closure_trial(stale,disposable=True):pass
        except ValueError:stale_rejected=True
        else:raise RuntimeError("Stale actual native closure admitted")
        return dict(seed=seed,source_sha256=source,actual_training_ticks=int(c.chemistry.tick),stored=len(chrono),edges=temporal.edges,addresses=temporal.address_pairs,
            graph=graph,language=language,eviction=dict(root=root,child=child,decisions=decisions,plan=plain(ev),stale_rejected=stale_rejected),initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[419,421,431]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[]
    for s in a.seeds:
        r=run(s);rows.append(r);print(s,len(r["graph"]),len(r["language"]),flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_OBSERVED_PREFIX_GUARD",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
