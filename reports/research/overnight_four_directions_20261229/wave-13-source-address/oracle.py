"""Stage-wise native DHT attribution. No target ID in candidate selection."""
import argparse,collections,heapq,json
from pathlib import Path
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def build(index,kind):
    d=SBCVSAShardedHippocampus(**{k:index[k] for k in ('n_shards','n_blocks','block_len','shard_capacity','n_lsh_buckets')})
    d.role_codes=[tuple(v) for v in index['role_codes']]
    for r in index['owners']:
        eid=d.store_composite_episode([tuple(v) for v in r[kind]],salience=r['salience'])
        assert eid==r['eid']
    return d

def buckets(d,q,mismatch):
    n=d.adaptive_num_probes(mismatch)
    return [sorted({d._lsh_bucket(c,p) for p in range(n)}|({(c[4]*131+c[5]*37+c[6]*7+c[7])%d.n_lsh_buckets} if n>=2 else set())) for c in q]

def raw_scan(d,q,probed):
    scores={};hits=collections.defaultdict(set);visited=collections.defaultdict(set);inspected=0
    for s,bs in enumerate(probed):
        seen=set()
        for b in sorted(bs):
            for eid,code,sal in d.shard_buckets[s].get(b,()):
                inspected+=1
                if eid in seen:continue
                live=d.episodes_vsa.get(eid);source=d.episode_slot_codes.get(eid)
                if live is None or live[1]!=sal or (source and tuple(code)!=tuple(source[s])):continue
                seen.add(eid);visited[eid].add(s)
                sim=d.block_similarity(q[s],code,sparse_activity=s==1)
                if sim>=.25:
                    scores[eid]=scores.get(eid,0.)+sim*(1.+.05*sal);hits[eid].add(s)
    return scores,hits,visited,inspected

def full(d,q,ids):
    scores={};hits=collections.defaultdict(set)
    for s in range(d.n_shards):
        for eid in sorted(ids):
            if eid not in d.episodes_vsa or eid not in d.episode_slot_codes:continue
            sal=d.episodes_vsa[eid][1];code=d.episode_slot_codes[eid][s]
            sim=d.block_similarity(q[s],code,sparse_activity=s==1)
            if sim>=.25:scores[eid]=scores.get(eid,0.)+sim*(1.+.05*sal);hits[eid].add(s)
    return scores,hits
def rank(scores,eid,k=5):
    ids=sorted(scores,key=lambda i:(-scores[i],i))
    if eid not in scores:return dict(rank=None,tie=None,top=ids[:k])
    x=scores[eid];g=sum(v>x for v in scores.values());e=sum(v==x for v in scores.values())
    return dict(rank=ids.index(eid)+1,tie=[g+1,g+e],raw=x,top=ids[:k])
def inspect(d,q,mismatch,expected,eid):
    q=[tuple(c) for c in q];p=buckets(d,q,mismatch);score,hits,visited,n=raw_scan(d,q,p)
    rank0=rank(score,eid);top=rank0['top']
    got=d.retrieve_multiprobe(q,ca1_mismatch=mismatch,top_k=5)
    assert got==expected
    assert top==got['top_episode_ids'] and n==got['inspected_records']
    assert [round(score[i]/d.n_shards,4) for i in top]==got['top_scores']
    assert [len(hits[i]) for i in top]==got['top_shard_hits']
    f0,_=full(d,q,score);f1,_=full(d,q,d.episodes_vsa)
    owner=d.episode_slot_codes[eid];sal=d.episodes_vsa[eid][1]
    detail=[]
    for s,code in enumerate(owner):
        actual=d.block_similarity(q[s],code,sparse_activity=s==1)
        owned=[b for b,entries in d.shard_buckets[s].items() if any(i==eid and tuple(c)==tuple(code) and ss==sal for i,c,ss in entries)]
        detail.append(dict(shard=s,probed=p[s],owned=sorted(owned),reachable=s in visited[eid],vote=s in hits[eid],sim=actual,contribution=actual*(1+.05*sal) if actual>=.25 else 0,exact=q[s]==tuple(code)))
    return dict(eid=eid,visited=sorted(visited[eid]),votes=sorted(hits[eid]),inspected=n,score=rank0,same_candidates_full=rank(f0,eid),full_bank=rank(f1,eid),detail=detail)
def run(receipt):
    r=json.load(open(receipt))['result'];out=[]
    for kind in ('native','aux'):
        d=build(r['index'],kind)
        for q in r['queries']:
            v=inspect(d,q['query_codes_'+kind],q['mismatch'],q[kind],q['eid'])
            out.append(dict(seed=r['seed'],kind=kind,i=q['i'],**v))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[r for p in a.paths for r in run(p)];a.out.write_text(json.dumps(rows,indent=2)+'\n')
    for kind in ('native','aux'):
        x=[r for r in rows if r['kind']==kind]
        print(kind,'top5',*[sum(r[k]['rank'] is not None and r[k]['rank']<=5 for r in x) for k in ('score','same_candidates_full','full_bank')])
        for r in x:
            if r['score']['rank'] is None or r['score']['rank']>5:
                print(r['seed'],r['i'],'native',r['score'].get('rank'),'same',r['same_candidates_full'].get('rank'),'full',r['full_bank'].get('rank'),'votes',r['votes'],'shard2',r['detail'][2]['sim'],r['detail'][2]['reachable'])
