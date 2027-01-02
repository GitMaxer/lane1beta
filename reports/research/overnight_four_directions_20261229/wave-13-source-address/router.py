"""Code-aware binary CA3 probe comparator and source-only candidate rerank."""
import argparse,json,collections
from pathlib import Path
import torch
from oracle import build,buckets,raw_scan,rank
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from competition import bipolar,build as memory_build,noisy,retrieve,score
from local_rules import storkey,variant

def second(d,q):return (q[4]*131+q[5]*37+q[6]*7+q[7])%d.n_lsh_buckets
def binary_neighbors(d,q):
    # Existing quantizer maps 0/1 reference output into two legal values
    # per block (including the native per-block modular offset).
    zero=d.vector_to_block_code(torch.zeros(128),2)
    one=d.vector_to_block_code(torch.ones(128),2)
    assert all(v in (zero[i],one[i]) for i,v in enumerate(q))
    out=[d._lsh_bucket(q),second(d,q)]
    for i in range(8):
        v=list(q);v[i]=one[i] if q[i]==zero[i] else zero[i]
        out.append(d._lsh_bucket(v) if i<4 else second(d,v))
    return list(dict.fromkeys(out))
def budgeted(d,q,mismatch):
    old=buckets(d,q,mismatch);old_cost=sum(len(d.shard_buckets[2].get(b,())) for b in old[2])
    opts=binary_neighbors(d,q[2]);chosen=[];spent=0
    for b in opts:
        cost=len(d.shard_buckets[2].get(b,()))
        if spent+cost<=old_cost:
            chosen.append(b);spent+=cost
    # Use remaining capacity on original buckets; no extra owner reads.
    for b in old[2]:
        if b not in chosen:
            cost=len(d.shard_buckets[2].get(b,()))
            if spent+cost<=old_cost:chosen.append(b);spent+=cost
    old[2]=sorted(chosen);return old
def rank_ref(scores,source,q,k=5):
    q=q.flatten()>0
    sims={eid:int(((source[eid].flatten()>0)==q).sum()) for eid in scores}
    ordered=sorted(scores,key=lambda i:(-sims[i],-scores[i],i))
    return ordered[:k],sims

def run(path):
    d0=json.load(open(path))['result'];d=build(d0['index'],'aux')
    x=torch.tensor([r['frozen_cue'] for r in d0['rows']]).unsqueeze(1);n=x.shape[-1]
    bank=memory_build(torch.zeros(n,n),torch.zeros(n,n),torch.zeros(n,n),x,x,[r['prompt'] for r in d0['rows']])
    st=variant(bank,w=storkey(x))
    source={r['eid']:(bank.anchors[i]>0).float() for i,r in enumerate(d0['rows'])}
    rows=[]
    for r in d0['queries']:
        # Offline matched receipt: source input was physically computed
        # and frozen cue SHA is identical on every source in scale checkpoints.
        # This is not a production owner lookup. Recompute the deterministic
        # reference perturbation from the recorded actual frozen source cue.
        q0=x[r['i']];z=noisy(q0,.2,d0['seed']*10000+r['i'])
        out,_,_=retrieve(st,z,6,'source_proj')
        q=[tuple(v) for v in r['query_codes_aux']]
        assert d.vector_to_block_code(out,2)==q[2] and score(out,bank.anchors,r['i'])==r['source_score']
        native=buckets(d,q,r['mismatch']);better=budgeted(d,q,r['mismatch'])
        s0,_,_,n0=raw_scan(d,q,native);s1,_,_,n1=raw_scan(d,q,better)
        assert n1<=n0 and rank(s0,r['eid'])['top']==r['aux']['top_episode_ids']
        ref0,sim0=rank_ref(s0,source,out);ref1,sim1=rank_ref(s1,source,out)
        rows.append(dict(seed=d0['seed'],eid=r['eid'],native_top=rank(s0,r['eid'])['top'],aware_top=rank(s1,r['eid'])['top'],
                         native_ref_top=ref0,aware_ref_top=ref1,known_reachable=r['eid'] in s0,aware_reachable=r['eid'] in s1,
                         native_cost=n0,aware_cost=n1,source_query_exact=int(((source[r['eid']]>0)==(out.flatten()>0)).sum()),
                         native_ref_tie=sum(v==sim0.get(r['eid'],-1) for v in sim0.values()),aware_ref_tie=sum(v==sim1.get(r['eid'],-1) for v in sim1.values())))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[r for p in a.paths for r in run(p)];a.out.write_text(json.dumps(rows,indent=2)+'\n')
    print({k:sum(r['eid'] in r[k] for r in rows) for k in ('native_top','aware_top','native_ref_top','aware_ref_top')})
    print('reachable',sum(r['known_reachable'] for r in rows),sum(r['aware_reachable'] for r in rows),'cost',sum(r['native_cost'] for r in rows),sum(r['aware_cost'] for r in rows))
