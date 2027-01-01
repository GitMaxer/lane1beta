"""Actual detached native outer replay/DHT, same retention with vs without atomic outer cleanup."""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch

from hmce_retention_qualification import CurrentHMCEGroups
from outer_hippo_retention import OuterHippocampusRetention, _DHTWrite, neural_pin, seal
from transactional_retention import TransactionalRetention, full_pin
from test_outer_hippo_retention import item,owner

def run(seed,cap,steps):
    a=CurrentHMCEGroups(f'bench-{seed}',('a','b','c'))
    permits=[];obs=[]
    for j in range(3):
        x=a.observe(f'x{j}',0,'a',f'entity[e{j}] name[A{j}] giver'.encode())
        y=a.observe(f'y{j}',0,'b',f'entity[e{j}] name[B{j}] receiver'.encode())
        r=a.qualify(y)
        assert r is not None
        permits.append(r);obs.append(x)
    h=owner(seed,cap,cap*2);naive=owner(seed,cap,cap*2)
    tx=OuterHippocampusRetention(h,a,2,2)
    p=TransactionalRetention(naive.vsa_dht,a,2,2)
    root=neural_pin(h);exact=0;stale_samples=[];early_stale=0;naive_s=[];outer_s=[]
    try:
        for i in range(steps):
            if i==steps//2:a.revoke(obs[2])
            permit=None if i%3==0 else permits[i%3-1] if i>=steps//2 else permits[(i//3+i)%3]
            args,kwargs=item(seed*1000+i)
            start=time.perf_counter();facade=_DHTWrite(p,permit,None)
            naive.vsa_dht=facade
            try:n=naive.store_episode(*args,**kwargs)
            finally:naive.vsa_dht=p.owner
            naive_s.append(time.perf_counter()-start)
            start=time.perf_counter();o=tx.store(*args,permit=permit,**kwargs);outer_s.append(time.perf_counter()-start)
            assert n and o and full_pin(h.vsa_dht)==full_pin(naive.vsa_dht)
            assert tx.p.groups==p.groups and tx.p.receipts==p.receipts and tx.p.counters==p.counters
            assert neural_pin(h)==neural_pin(naive)==root
            def prune_stale(episodes,live):
                result=[];stale=0
                for ep in episodes:
                    if len(ep)>5 and isinstance(ep[5],dict):
                        pl=dict(ep[5])
                        if 'dht_episode_id' in pl and pl['dht_episode_id'] not in live:
                            pl.pop('dht_episode_id');stale+=1
                        result.append((*ep[:5],pl,*ep[6:]))
                    else:result.append(ep)
                return result,stale
            clean,stale=prune_stale(naive.episodes,naive.vsa_dht.episodes_vsa)
            assert seal(clean)==seal(h.episodes) and h.episode_epochs==naive.episode_epochs
            assert h._episode_keys==naive._episode_keys
            stale_samples.append(stale)
            if stale and len(h.vsa_dht.episodes_vsa)<cap:early_stale+=1
            exact+=1
        report=tx.verify()
        before=report;refs=tuple(id(v)for v in vars(h).values());dhtroot=h.vsa_dht.__dict__
        for inj in ('after_dht','before_commit','after_dht_swap','after_replay_swap','after_policy_swap'):
            args,kwargs=item(seed*1000+steps+1)
            try:tx.store(*args,permit=permits[0],inject=inj)
            except ValueError:pass
            else:raise AssertionError(inj)
            assert tx.verify()==before and tuple(id(v)for v in vars(h).values())==refs and h.vsa_dht.__dict__ is dhtroot
        return dict(seed=seed,capacity=cap,writes=steps,exact_DHT_and_clean_replay=exact,
                    stale_naive_observations=sum(x>0 for x in stale_samples),stale_naive_max=max(stale_samples),
                    stale_naive_below_capacity=early_stale,outer_stale=0,exact_rollbacks=5,
                    naive_median_s=statistics.median(naive_s),outer_median_s=statistics.median(outer_s),
                    naive_total_s=sum(naive_s),outer_total_s=sum(outer_s),final=report)
    finally:tx.close();p.close();a.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);x=ap.parse_args()
    torch.set_num_threads(1);out={'status':'in_progress','rows':[]}
    def save():
        t=x.out.with_suffix('.tmp');t.write_text(json.dumps(out,indent=2));t.replace(x.out)
    save()
    for seed in (9591,9593):
        for cap in (8,32):
            out['rows'].append(run(seed,cap,cap*4));save()
    out['status']='complete';save()
