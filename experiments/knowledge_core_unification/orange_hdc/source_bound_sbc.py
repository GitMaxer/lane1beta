"""Reversible typed source address transform; preserves sparse DG inactivity."""
import hashlib,json
import numpy as np
from native_flat_scope import require

def key_bytes(key):
    require(type(key)is tuple and all(type(x)is str for x in key)and len(key)==6,'exact declared typed semantic slot')
    return json.dumps(key,separators=(',',':'),ensure_ascii=False).encode()
def transform(codes,key,n,block_len,seed,inverse=False):
    require(type(codes)is tuple and len(codes)==4 and all(type(c)is tuple and len(c)==n and all(type(x)is int and 0<=x<block_len for x in c)for c in codes),'actual bounded SBC geometry')
    require(type(seed)is int and n>0 and block_len>1,'fixed source binding geometry')
    h=hashlib.sha256(b'lane.hdc.source-sbc.v1\0'+str(seed).encode()+b'\0'+key_bytes(key)).digest()
    rng=np.random.default_rng(int.from_bytes(h[:8],'big'));offset=rng.integers(0,block_len,(4,n));perm=rng.permutation(n)
    out=[]
    for j,c in enumerate(codes):
        x=np.asarray(c,np.int32)
        if j==1:
            inactive=(round(.5*(block_len-1))+3*np.arange(n))%block_len
            if inverse:
                relative=(x-inactive)%block_len;q=np.empty(n,np.int32);q[perm]=relative;y=(q+inactive)%block_len
            else:
                relative=(x-inactive)%block_len;y=(relative[perm]+inactive)%block_len
        else:y=(x+(-1 if inverse else 1)*offset[j])%block_len
        out.append(tuple(map(int,y)))
    return tuple(out)
def similarity(a,b,n,bl,shard):
    if shard!=1:return sum(x==y for x,y in zip(a,b))/n
    inactive=tuple((round(.5*(bl-1))+3*i)%bl for i in range(n));aa={i for i,x in enumerate(a)if x!=inactive[i]};bb={i for i,x in enumerate(b)if x!=inactive[i]};u=aa|bb
    return len(aa&bb)/len(u)if u else 0.
def rank(query,table,n,bl):
    scored=[]
    for row in table:
        score=0.
        for j,(a,b)in enumerate(zip(query,row['codes'])):
            z=similarity(a,b,n,bl,j)
            if z>=.25:score+=z*(1+.05*row['salience'])
        if score:scored.append((row['episode_id'],score))
    return sorted(scored,key=lambda x:(-x[1],x[0]))[:5]
def audit(rows,n,bl):
    require(rows and len({r['episode_id']for r in rows})==len(rows),'actual historical roster')
    results=[]
    for seed in(13101,13103,13105,13107):
        encoded=[]
        for r in rows:
            c=transform(r['codes'],r['key'],n,bl,seed)
            require(transform(c,r['key'],n,bl,seed,True)==r['codes'],'exact inverse source SBC')
            encoded.append({**r,'codes':c})
        same=0;cross0=[];cross1=[]
        for i,a in enumerate(rows):
            for j,b in enumerate(rows[:i]):
                raw=[similarity(a['codes'][s],b['codes'][s],n,bl,s)for s in range(4)]
                new=[similarity(encoded[i]['codes'][s],encoded[j]['codes'][s],n,bl,s)for s in range(4)]
                if a['key']==b['key']:require(raw==new,'same qualified semantic slot geometry exact');same+=1
                else:cross0.append(raw);cross1.append(new)
        q=[]
        for i,r in enumerate(rows):
            relevant={a['episode_id']for a in rows if a['key']==r['key'] and a['episode_id']!=r['episode_id']}
            if not relevant:continue
            raw=rank(r['codes'],[a for a in rows if a['episode_id']!=r['episode_id']],n,bl)
            new=rank(encoded[i]['codes'],[a for a in encoded if a['episode_id']!=r['episode_id']],n,bl)
            q.append(dict(episode_id=r['episode_id'],relevant=sorted(relevant),raw=[a for a,_ in raw],bound=[a for a,_ in new],raw_top1=bool(raw and raw[0][0]in relevant),bound_top1=bool(new and new[0][0]in relevant),raw_top5=bool(relevant&{a for a,_ in raw}),bound_top5=bool(relevant&{a for a,_ in new}),metadata_top1=True))
        results.append(dict(seed=seed,same_slot_pairs=same,cross_pairs=len(cross0),cross_raw_mean=np.mean(cross0,axis=0).tolist()if cross0 else None,cross_bound_mean=np.mean(cross1,axis=0).tolist()if cross1 else None,queries=q))
    return results
