"""Directed typed successor channel through actual native PPR.
Native training, witnessed DHT stores, query-specific transition mixing.
"""
from __future__ import annotations
import argparse,json
from contextlib import nullcontext
from pathlib import Path
from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_chronology import dht_chronology_trial
from ziwago.research.cam_dht_successor import bind_temporal_index,temporal_dht_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

SEEDS={"train":(11,23,37),"dev":(41,67),"test":(71,83,97)}
ARMS={"native":None,"zero":0.,"mixed":.5,"temporal":1.}

def reference_ppr(adj,nxt,seed,mix,horizon):
    curr={seed:1.};alpha=.85
    for _ in range(horizon):
        nx={seed:1-alpha}
        for u,pu in sorted(curr.items()):
            if pu<1e-6:continue
            neighbors=sorted(adj.get(u,{}).items());total=sum(w for _,w in neighbors)
            assoc=[(v,w/max(1e-6,total)) for v,w in neighbors] if neighbors else [(u,1.)]
            probs={}
            for v,w in assoc:
                if mix<1:probs[v]=probs.get(v,0.)+(1-mix)*w
            if mix>0:
                v=nxt.get(u,u);probs[v]=probs.get(v,0.)+mix
            for v,w in sorted(probs.items()):
                nx[v]=nx.get(v,0.)+alpha*pu*w
        curr=nx
    return [(v,round(p,5)) for v,p in sorted(curr.items(),key=lambda z:(-z[1],z[0]))[:3]]

def run(seed,split,order,capacity=None):
    c,*_=_build_forks(seed)
    if capacity is not None:c.life.hippo.episodic.vsa_dht.shard_capacity=capacity
    positions=list(range(8)) if order=="interleaved" else [0,2,4,6,1,3,5,7]
    pairs=[TokenizedDialogPair("cam_xxviii_explicit_synthetic_presentation",c.encode_text(SPECS[i][0]),c.encode_text(SPECS[i][1]),2.5,split="train") for i in positions]
    declarations=tuple((f"trajectory-{i%2}",i//2) for i in positions)
    source=runtime_source_sha256();origin=c.export_runtime_state();sha=data_sha256(origin)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True), dht_chronology_trial(c,mode="provenance_only",anchor_sha256=sha,source_sha256=source,disposable=True) as receipts:
            trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        post=_identity(c);h=c.life.hippo.episodic;dht=h.vsa_dht
        index=bind_temporal_index(h,receipts,namespace=data_sha256(["camxxviii",manifest,seed]),disposable=True)
        adj=dht.ppr_adj;nxt=dict(index.edges);rows=[]
        if capacity is None and len(nxt)!=6:raise RuntimeError("Six actual witnessed resident edges required")
        for i in sorted(dht.episodes_vsa):
            for horizon in (1,15):
                for name,mix in ARMS.items():
                    ctx=nullcontext([]) if mix is None else temporal_dht_trial(index,mix=mix,disposable=True)
                    with ctx as q:
                        actual=dht.ppr_associative_recall(seed_episode_ids=[i],max_iters=horizon,top_k=3)
                    expected=reference_ppr(adj,nxt,i,0. if mix is None else mix,horizon)
                    if expected!=list(zip(actual["ranked_episode_ids"],actual["ranked_scores"],strict=True)):
                        raise RuntimeError("Native PPR typed channel differs from independent iteration")
                    if mix is not None and len(q)!=1:raise RuntimeError("Missing native typed graph receipt")
                    if mix==1. and horizon==1 and i in nxt and actual["ranked_episode_ids"][0]!=nxt[i]:
                        raise RuntimeError("Pure typed actual next query not first")
                    rows.append(dict(seed_episode_id=i,horizon=horizon,arm=name,mix=mix,
                        expected_next=nxt.get(i),actual=actual,scope=q))
        if _identity(c)!=post:raise RuntimeError("Read-only native temporal query changed receiver")
        return dict(seed=seed,split=split,order=order,capacity=capacity,source_sha256=source,manifest=manifest,
                    positions=positions,ticks=int(c.chemistry.tick),training_updates=trained["spiking_token_updates"],
                    edges=index.edges,addresses=index.address_pairs,rows=rows,
                    adjacency={int(i):{int(j):float(w) for j,w in v.items()} for i,v in adj.items()})
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Exact temporal graph origin not restored")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--split",nargs="+",choices=list(SEEDS),default=list(SEEDS));p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or len(set(a.split))!=len(a.split):p.error("Unused output and unique seed splits")
    rows=[]
    for split in a.split:
        for seed in SEEDS[split]:
            for order in ("interleaved","contiguous"):
                r=run(seed,split,order);rows.append(r)
                print(split,seed,order,len(r["edges"]),len(r["rows"]),flush=True)
    ev=run(SEEDS[a.split[0]][0],a.split[0],"interleaved",capacity=1)
    if ev["edges"]:raise RuntimeError("Temporal edge invented after eviction")
    with a.out.open("x") as f:json.dump(dict(status="NATIVE_DHT_TYPED_SUCCESSOR_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,eviction=ev,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
