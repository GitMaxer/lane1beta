import argparse,json,statistics,time
from pathlib import Path
from hmce_retention_qualification import CurrentHMCEGroups
from outer_hippo_retention import OuterHippocampusRetention,neural_pin,replay_pin,REPLAY
from multiconcept_cow import OuterMultiConceptCow
from transactional_retention import full_pin
from test_outer_hippo_retention import item,owner

def run(seed,cap,steps):
    a=CurrentHMCEGroups(f'multi-{seed}',('a','b','c'));permits=[];obs=[]
    for j in range(3):
        x=a.observe(f'x{j}',0,'a',f'entity[e{j}] name[A{j}] giver'.encode())
        y=a.observe(f'y{j}',0,'b',f'entity[e{j}] name[B{j}] receiver'.encode())
        permits.append(a.qualify(y));obs.append(x)
    h=owner(seed,cap,cap*2);q=owner(seed,cap,cap*2)
    ref=OuterHippocampusRetention(h,a,2,2);fast=OuterMultiConceptCow(q,a,2,2)
    times=[[],[]];n=0;root=neural_pin(h);edges=0
    try:
        for i in range(steps):
            if i==steps//2:a.revoke(obs[2])
            permit=None if i%3==0 else permits[i%3-1] if i>=steps//2 else permits[(i//3+i)%3]
            args,kw=item(seed*1000+i)
            kw['concepts']=['A',f'B{i%4}',f'C{i%3}']if i%2 else [f'C{i%3}',f'B{i%4}']
            results=[]
            for j,obj in enumerate((ref,fast)):
                t=time.perf_counter();results.append(obj.store(*args,permit=permit,**kw));times[j].append(time.perf_counter()-t)
            assert results==[True,True]
            assert full_pin(h.vsa_dht)==full_pin(q.vsa_dht) and replay_pin(h)==replay_pin(q)
            assert neural_pin(h)==neural_pin(q)==root
            assert ref.p.groups==fast.p.groups and ref.p.receipts==fast.p.receipts and ref.p.counters==fast.p.counters
            edges=max(edges,sum(len(v)for v in q.vsa_dht.concept_adj.values()));n+=1
        before=fast.verify();root=q.vsa_dht.__dict__;refs=tuple(getattr(q,k)for k in REPLAY)
        args,kw=item(seed*1000+steps);kw['concepts']=['A','B1','C1']
        for point in ('after_dht','before_commit','after_dht_swap','after_replay_swap','after_policy_swap'):
            try:fast.store(*args,permit=permits[0],inject=point,**kw)
            except ValueError:pass
            else:raise AssertionError(point)
            assert fast.verify()==before and q.vsa_dht.__dict__ is root and all(getattr(q,k)is v for k,v in zip(REPLAY,refs))
        return dict(seed=seed,capacity=cap,writes=n,exact_DHT_replay_physics=n,rollback=5,max_concept_edges=edges,
                    reference_median_s=statistics.median(times[0]),cow_median_s=statistics.median(times[1]),
                    reference_total_s=sum(times[0]),cow_total_s=sum(times[1]),final=before)
    finally:ref.close();fast.close();a.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out={'status':'in_progress','rows':[]}
    def save():
        t=args.out.with_suffix('.tmp');t.write_text(json.dumps(out,indent=2));t.replace(args.out)
    save()
    for seed in (9751,9753):
        for cap in (8,32):
            out['rows'].append(run(seed,cap,cap*4));save()
    out['status']='complete';save()
