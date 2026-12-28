"""Actual native context-restricted source-bucket expansion and Life access."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase48 import make,_build_forks,MODULES,MODE
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_eligible_bucket import eligible_bucket_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def run(seed,load):
    c,*_=_build_forks(seed);keys=tuple(FactKey(f"entity-{k}","response",f"scenario-{k}") for k in range(load//8));pairs,dec,line=make(c,keys)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(
            c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["eligible-buckets",seed,manifest]),disposable=True)
        h=index.owner;dht=h.vsa_dht;dual=c.life.hippo;ids=sorted(dht.episodes_vsa);assert len(ids)==load
        # Actual source registry and bucket contents for independent scores.
        bank=dict(sources=dht.episode_slot_codes,salience={i:v[1] for i,v in dht.episodes_vsa.items()},buckets=dht.shard_buckets,
                  adjacency=dht.ppr_adj,n_blocks=dht.n_blocks,block_len=dht.block_len,n_shards=dht.n_shards,n_lsh_buckets=dht.n_lsh_buckets)
        known=chrono[-1]["terminal_tick"];scenarios=[(k,v,t) for k in keys[:2] for v,t in ((0,known),(15,known),(46,known),(0,0))]
        graph=[];life=[]
        cueids=ids[:min(8,len(ids))]
        for key,v,k in scenarios:
            for eid in cueids:
                cue=dht.episode_slot_codes[eid];arms={}
                for mode in ("native","expand"):
                    with eligible_bucket_trial(index,key,valid_at=v,known_at=k,mode=mode,disposable=True) as (d,rec,exp):
                        direct=dht.retrieve_multiprobe(cue,ca1_mismatch=.25,top_k=3)
                        ppr=dht.ppr_associative_recall(query_slot_codes=cue,top_k=5,_query_retrieval=direct)
                    arms[mode]=dict(decision=d,direct=direct,ppr=ppr,receipts=rec,expansions=exp)
                assert arms["native"]["decision"]==arms["expand"]["decision"]
                graph.append(dict(key=key.__dict__,v=v,k=k,cue=eid,arms=arms))
            # Directly scope actual physiological recalls, not just post-hoc
            # language consumer filtering of an identical already-produced out.
            eid=cueids[0];ep=next(e for e in h.episodes if e[5]["dht_episode_id"]==eid);cue=ep[5]["query"].clone()
            arms={}
            for mode in ("native","expand"):
                with c.evaluation_context(strict_content=True),eligible_bucket_trial(index,key,valid_at=v,known_at=k,mode=mode,disposable=True) as (d,rec,exp):
                    rows=[]
                    for _ in range(12):
                        before=int(c.chemistry.tick);c.life.tick(c,cue.clone(),token_event=True);hip=c.life._last_hippo
                        assert hip is not None and int(c.chemistry.tick)==before+1
                        votes,status,diag=dual.language_evidence(hip,cue,[],return_diagnostics=True)
                        rows.append(dict(tick=before+1,recalled_ids=hip.recalled_episode_ids,votes=votes,status=status,diagnostics=diag))
                assert _identity(c)==anchor
                arms[mode]=dict(decision=d,rows=rows,receipts=rec,expansions=exp)
            assert arms["native"]["decision"]==arms["expand"]["decision"]
            assert [r["tick"] for r in arms["native"]["rows"]]==[r["tick"] for r in arms["expand"]["rows"]]
            life.append(dict(key=key.__dict__,v=v,k=k,cue=eid,arms=arms))
        assert _identity(c)==anchor
        print(seed,load,len(graph),len(life),sum(bool(x["arms"]["native"]["direct"]["top_episode_ids"]) for x in graph),
               sum(bool(x["arms"]["expand"]["direct"]["top_episode_ids"]) for x in graph),flush=True)
        return dict(seed=seed,load=load,source_sha256=source,stored=len(chrono),actual_training_ticks=int(c.chemistry.tick),bank=bank,graph=graph,life=life,initial_restored=True)
    finally:c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[829,839,853]);p.add_argument("--loads",type=int,nargs="+",default=[8,32]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or any(x not in (8,32) for x in a.loads):p.error("Bounded conditions")
    rows=[run(s,n) for s in a.seeds for n in a.loads]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_ELIGIBLE_BUCKET_EXPANSION",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
