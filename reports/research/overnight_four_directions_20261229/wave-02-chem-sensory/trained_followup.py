"""ACh at actual local CA3 learned state, not full organism training."""
import argparse,copy,json,subprocess
from pathlib import Path
import torch
from probe import PIN,ASSETS,SOURCES,digest,thash,core
from ziwago.organism.trainer_handoff import runtime_source_sha256

def pad(h,relay):
    x=torch.tensor(relay,dtype=torch.float32).reshape(1,-1)
    return torch.nn.functional.pad(x,(0,max(0,h.cfg.n_ec-x.shape[1])))[:,:h.cfg.n_ec]
def hd(a,b):return sum(x!=y for x,y in zip(a,b))
def sha_weights(h):return {k:thash(getattr(h,k)) for k in ('w_ca3','w_ca3_seq','w_ca3_assoc','w_concept','dg_usage')}
@torch.no_grad()
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
    old=json.loads(a.receipt.read_text())
    assert old['source']==PIN and old['physical_ticks']==256
    torch.set_num_threads(1);torch.set_num_interop_threads(1);result=[]
    for seed in (71,72):
        c=core(a,seed);h=c.life.hippo.episodic
        reference=sorted([r for r in old['rows'] if r['seed']==seed and r['arm']=='central'],key=lambda x:x['source'])
        relays=[r['ticks'][0]['vectors']['relay'] for r in reference]
        before=sha_weights(h)
        # 32 actual local native writes in four passes; no task responses and no
        # whole Flat SLL/cortical updates. Reset adjacency between passes.
        for epoch in range(4):
            h.reset_ca3_sequence()
            for r in relays:h.step(pad(h,r),ach=.875,adenosine=0.,learn=True)
        after=sha_weights(h)
        assert h.n_stored==32 and after['w_ca3']!=before['w_ca3']
        bank=copy.deepcopy(h);anchors=[]
        # Observed learned population captures at high ACh, each from same
        # learned starting state. Store using the actual native DHT pipeline.
        for r in relays:
            q=copy.deepcopy(h);o=q.step(pad(q,r),ach=.875,adenosine=0.,learn=False)
            id0=bank.vsa_dht.next_ep_id
            assert bank.store_episode(o.ec,o.dg,o.ca3,error=.5,uncertainty=.1,context=q._context_ema)
            anchors.append(id0)
        pairs=[]
        for i,r in enumerate(relays):
            arms={}
            for name,ach in (('low',.125),('mid',.5),('high',.875)):
                q=copy.deepcopy(h);o=q.step(pad(q,r),ach=ach,adenosine=0.,learn=False)
                assert sha_weights(q)==after
                codes=q.modality_codes(o.ec,dg=o.dg,ca3=o.ca3,context=q._context_ema)
                index=bank.vsa_dht.retrieve_multiprobe(codes,ca1_mismatch=.35,top_k=5)
                arms[name]=dict(ec=thash(o.ec),ec_gated=thash(o.ec_gated),dg=thash(o.dg),ca3=thash(o.ca3),dg_values=o.dg.tolist(),ca3_values=o.ca3.tolist(),codes=codes,steps=q.last_ca3_metrics['n_steps'],mismatch=float(o.mismatch),dht_ids=index['top_episode_ids'],target=anchors[i],correct=bool(index['top_episode_ids']) and index['top_episode_ids'][0]==anchors[i])
            lo,hi=arms['low'],arms['high']
            pairs.append(dict(source=i,arms=arms,code_hd=[hd(x,y) for x,y in zip(lo['codes'],hi['codes'])],dg_hd=int((torch.tensor(lo['dg_values'])!=torch.tensor(hi['dg_values'])).sum()),ca3_hd=int((torch.tensor(lo['ca3_values'])!=torch.tensor(hi['ca3_values'])).sum())))
        result.append(dict(seed=seed,local_updates=h.n_stored,physical_ticks=int(c.chemistry.tick),weights_before=before,weights_after=after,pairs=pairs));print(seed,h.n_stored,flush=True)
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),native_local_ca3_writes=sum(r['local_updates'] for r in result),physical_ticks=0,rows=result),f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
