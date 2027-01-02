"""Complementary source readouts; share existing physical shards, not blind D growth."""
import argparse,copy,json
from pathlib import Path
import torch
from oracle import build,buckets,raw_scan,rank
from router import binary_neighbors,rank_ref
from competition import build as memory_build,noisy,retrieve,score
from local_rules import storkey,variant

def rotate(y):
    # Fixed disjoint 16-sample view of same 128-coordinate population.
    return torch.roll(y,64,dims=-1)

def view_index(index,source):
    new=copy.deepcopy(index)
    d=build(index,'aux')
    for r in new['owners']:
        r['aux'][2]=list(d.vector_to_block_code(rotate(source[r['eid']]),2))
    return build(new,'aux')

def source_scan(d,q,bs):
    return raw_scan(d,q,[[] if i!=2 else bs for i in range(d.n_shards)])[0]

def dual_search(d0,d1,q0,q1,mismatch,source,y,bounded):
    p0=buckets(d0,q0,mismatch);p1=buckets(d1,q1,mismatch)
    shared,shared_hits,_,cost=raw_scan(d0,q0,[[] if s==2 else b for s,b in enumerate(p0)])
    base_cost=sum(len(d0.shard_buckets[2].get(b,())) for b in p0[2])
    opts0=binary_neighbors(d0,q0[2]);opts1=binary_neighbors(d1,q1[2])
    chosen=[[],[]];spent=0
    if bounded:
        # Primary+secondary alternate first; matched real source bucket-entry
        # budget, no target IDs, no new physical shard scans.
        for j in range(max(len(opts0),len(opts1))):
            for m,(d,opts) in enumerate(((d0,opts0),(d1,opts1))):
                if j>=len(opts):continue
                b=opts[j];n=len(d.shard_buckets[2].get(b,()))
                if b not in chosen[m] and spent+n<=base_cost:chosen[m].append(b);spent+=n
        for m,(d,bs) in enumerate(((d0,p0[2]),(d1,p1[2]))):
            for b in bs:
                n=len(d.shard_buckets[2].get(b,()))
                if b not in chosen[m] and spent+n<=base_cost:chosen[m].append(b);spent+=n
    else:
        chosen=[p0[2],p1[2]]
        spent=sum(len(d.shard_buckets[2].get(b,())) for d,bs in ((d0,chosen[0]),(d1,chosen[1])) for b in bs)
    a=source_scan(d0,q0,chosen[0]);b=source_scan(d1,q1,chosen[1])
    ids=set(shared)|set(a)|set(b)
    scores={i:shared.get(i,0)+max(a.get(i,0),b.get(i,0)) for i in ids}
    top,sim=rank_ref(scores,source,y)
    return dict(top=top,ids=sorted(ids),cost=cost+spent,native_cost=cost+base_cost,source_cost=spent,source0=len(a),source1=len(b),tie_max=max(sim.values(),default=-1),raw_scores=scores,shard_hits={i:len(set(shared_hits.get(i,set()))|({2} if i in a or i in b else set())) for i in ids})

def run(path):
    d0=json.load(open(path))['result'];d=build(d0['index'],'aux')
    x=torch.tensor([r['frozen_cue'] for r in d0['rows']]).unsqueeze(1);n=x.shape[-1]
    bank=memory_build(torch.zeros(n,n),torch.zeros(n,n),torch.zeros(n,n),x,x,[r['prompt'] for r in d0['rows']])
    st=variant(bank,w=storkey(x))
    source={r['eid']:(bank.anchors[i]>0).float() for i,r in enumerate(d0['rows'])}
    d1=view_index(d0['index'],source);rows=[]
    for r in d0['queries']:
        z=noisy(x[r['i']],.2,d0['seed']*10000+r['i']);out,_,_=retrieve(st,z,6,'source_proj')
        q0=[tuple(v) for v in r['query_codes_aux']];assert d.vector_to_block_code(out,2)==q0[2] and score(out,bank.anchors,r['i'])==r['source_score']
        q1=list(q0);q1[2]=d1.vector_to_block_code(rotate(out),2)
        p0=buckets(d,q0,r['mismatch']);p1=buckets(d1,q1,r['mismatch'])
        s0,_,_,n0=raw_scan(d,q0,p0);s1,_,_,n1=raw_scan(d1,q1,p1)
        t0,_=rank_ref(s0,source,out);t1,_=rank_ref(s1,source,out)
        a=dual_search(d,d1,q0,q1,r['mismatch'],source,out,False)
        b=dual_search(d,d1,q0,q1,r['mismatch'],source,out,True)
        assert b['cost']<=n0 and b['native_cost']==n0
        rows.append(dict(seed=d0['seed'],eid=r['eid'],native=r['aux']['top_episode_ids'],one_ref=t0,alt_ref=t1,dual=a,matched=b,original_cost=n0,alt_cost=n1))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[r for p in a.paths for r in run(p)];a.out.write_text(json.dumps(rows,indent=2)+'\n')
    print({k:sum(r['eid'] in r[k] for r in rows) for k in ('native','one_ref','alt_ref')})
    for k in ('dual','matched'):print(k,'top5',sum(r['eid'] in r[k]['top'] for r in rows),'reachable',sum(r['eid'] in r[k]['ids'] for r in rows),'cost',sum(r[k]['cost'] for r in rows),'base',sum(r['original_cost'] for r in rows))
