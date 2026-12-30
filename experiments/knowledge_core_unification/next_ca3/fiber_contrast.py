"""Bounded component-only role contrast geometry. No target inference or runtime integration."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import torch
from component_probe import observe,digest,score,margin,noisy,unit
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from knowledge_core import KnowledgeCore,Evidence,Cue

SEEDS=(16103,16111,16127)
MODES=('zano','split','contrast_1','contrast_3')
NOISE=(0.,.25,.5)

def coord(k,fib,a,b,occ,mode):
    if mode=='zano':
        x=fib.sketch(occ) if occ else fib.bind('source',a)+fib.bind('target',b)
    else:
        # Fixed source-independent orthogonal pair chart; order contrast is
        # enhanced without access to CA3, target logits, labels, or outcomes.
        z,w=k.anchors.code(a), k.anchors.code(b)
        if mode=='split':x=np.concatenate((z[:32],w[:32]))
        else:
            gain=1. if mode=='contrast_1' else 3.
            x=np.concatenate((z+w,w-z)) # conceptual 128D raw chart
            x=np.concatenate((x[:32],gain*x[96:128])) # fixed complementary 32D projections
    return unit(torch.tensor(np.array(x,copy=True),dtype=torch.float32))

def source_row(k,scope,occ,ab,receipts):
    for j in range(2):
        e=Evidence(scope,f'{occ}:e{j}',occ,f'w{j}',f'{occ}:group{j}',-1,'append',tuple(zip(k.roles,ab)))
        k.observe(e);receipts.append(e.__dict__)

def auth_check(k,scope,query_id,a,b,owner,raw):
    # Explicit externally observed cue receipt per witness, not based on CA3 confidence.
    refs=tuple((f'{query_id}:{j}',f'{query_id}:group{j}') for j in range(2))
    cue=Cue('source',a,refs,query_id)
    forged=k.query(scope,(cue,),'target')
    assert forged.status=='candidate_only' and forged.identity is None
    for e,g in refs:k.observe_cue(scope,query_id,'source',a,e,g);raw.append((scope,query_id,'source',a,e,g))
    legal=k.query(scope,(cue,),'target');assert legal.status=='observed' and legal.identity==b and legal.occurrences==(owner,) and not legal.execution_permitted
    swapped=k.query(scope,(Cue('source',b,refs,query_id),),'target')
    assert swapped.status=='candidate_only' and swapped.identity is None
    return {'pre_registration':forged.status,'observed':legal.status,'mismatched_identity':swapped.status}

def run(seed,scenes=6):
    g=np.random.default_rng(seed);py=random.getstate();np_rng=np.random.get_state();torch_rng=torch.get_rng_state().clone()
    base=Hippocampus(HippocampusCfg(),seed=seed);before=digest(base);base_rng=base._rng.get_state().clone()
    k=KnowledgeCore(roles=('source','target'));rows=[];source=[];cues=[]
    for scene in range(scenes):
        scope=f's{scene}';a,b,c,d,u,v=(f'{scope}:{i}' for i in range(6))
        for e in (a,b,c,d,u,v):k.add_anchor(e,g.normal(size=64))
        pairs=[(a,b),(b,a),(c,d),(d,c)];occs=[f'{scope}:occ{i}'for i in range(4)]
        for j,ab in enumerate(pairs):source_row(k,scope,occs[j],ab,source)
        _,fib,_,auth,_=k._scope(scope);assert set(auth)==set(occs)
        auth_checks=[auth_check(k,scope,f'{scope}:query{j}',*ab,occs[j],cues)for j,ab in enumerate(pairs)]
        unknown=k.query(scope,(Cue('source',u,()),),'target');assert unknown.status=='candidate_only' and unknown.identity is None
        for mode in MODES:
            xs=[coord(k,fib,*ab,o,mode) for ab,o in zip(pairs,occs)]
            # Never include unknown identity via nearest stored source. Only
            # stock ZANO row sketch requires anchor membership; use isolated
            # chart with the same deterministic role operations for unknowns.
            if mode=='zano':
                from connectome import RelationalFiberConnectome
                u_fib=RelationalFiberConnectome({u:k.anchors.code(u),v:k.anchors.code(v)},k.roles)
            else:u_fib=fib
            uk=coord(k,u_fib,u,v,None,mode)
            h=copy.deepcopy(base);anchor_obs=[observe(base,x)for x in xs]
            for obs in anchor_obs:h.reset_ca3_sequence();h.ca3_store(obs['pre'])
            h.reset_ca3_sequence();bank=[h._binarize(o['pre'])>0 for o in anchor_obs];old=digest(h);oldrng=h._rng.get_state().clone();trials=[]
            for owner,x in enumerate(xs):
                for nidx,amount in enumerate(NOISE):
                    ng=torch.Generator().manual_seed(seed*10000+scene*100+owner*10+nidx)
                    q=noisy(x,ng,amount);act=observe(h,q);sham=observe(h,q,True)
                    pm,sm,rm=[score(z,bank) for z in (act['pre'],act['post'],sham['post'])]
                    trials.append(dict(owner=owner,noise=amount,input=q.tolist(),energy=float(q.square().sum()),dg=act['dg'].tolist(),pre=act['pre'].tolist(),post=act['post'].tolist(),sham=sham['post'].tolist(),pre_scores=pm,post_scores=sm,sham_scores=rm,
                        pre_margin=margin(pm,owner),post_margin=margin(sm,owner),sham_margin=margin(rm,owner),frob=act['recurrent_rms'],sham_frob=sham['recurrent_rms'],steps=act['steps'],sham_steps=sham['steps']))
            uu=observe(h,uk);ss=score(uu['post'],bank);ordered=sorted(ss,reverse=True)
            assert digest(h)==old and torch.equal(h._rng.get_state(),oldrng)and h.tick_n==base.tick_n
            rows.append(dict(mode=mode,scene=scene,scope=scope,auth=auth_checks,unknown=dict(status=unknown.status,raw_scores=ss,top_gap=ordered[0]-ordered[1]),clean_input=[x.tolist()for x in xs],bank=[b.tolist()for b in bank],pair_cos=[float(xs[j]@xs[j+1])for j in (0,2)],trials=trials,owner_sha=old,clock=h.tick_n))
    assert digest(base)==before and torch.equal(base._rng.get_state(),base_rng)and torch.equal(torch.get_rng_state(),torch_rng)and random.getstate()==py
    nn=np.random.get_state();assert nn[0]==np_rng[0] and np.array_equal(nn[1],np_rng[1]) and nn[2:]==np_rng[2:]
    return dict(seed=seed,records=rows,source=source,cues=cues,anchors={i:v.tolist()for i,v in k.anchors.mapping().items()},base_sha=before)

def summarize(runs):
    result={}
    for mode in MODES:
        rows=[r for s in runs for r in s['records']if r['mode']==mode];ts=[v for r in rows for v in r['trials']]
        result[mode]=dict(scenes=len(rows),role_swap_cos_mean=float(np.mean([x for r in rows for x in r['pair_cos']])),unknown_positive_gap=sum(r['unknown']['top_gap']>0 for r in rows),unknown_authorized=0,legal_source_receipts=sum(len(r['auth'])for r in rows),
            bank_alias_count=sum(len(r['bank'])-len(set(tuple(b)for b in r['bank']))for r in rows),max_input_energy_delta=max(abs(v['energy']-1)for v in ts),max_frob_delta=max(abs(v['frob']-v['sham_frob'])for v in ts),by_noise={str(n):dict(n=sum(v['noise']==n for v in ts),**{t:sum(v[t+'_margin']>0 for v in ts if v['noise']==n)for t in ('pre','post','sham')})for n in NOISE})
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);t=time.monotonic();runs=[run(s)for s in SEEDS];raw=a.out.with_suffix('.raw.json.gz')
    with raw.open('xb') as f,gzip.GzipFile(filename='',fileobj=f,mtime=0,compresslevel=5)as z:z.write(json.dumps(runs,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    result=dict(status='component_only_no_activation',seeds=SEEDS,summary=summarize(runs),raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),native_source_sha256=hashlib.sha256(Path(__import__('ziwago.memory.hippocampus',fromlist=['']).__file__).read_bytes()).hexdigest(),wall_seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
