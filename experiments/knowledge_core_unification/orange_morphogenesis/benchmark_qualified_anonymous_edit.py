"""M437 anonymous operation applicability, two fresh held corpus families.
EWT-only catalog and separate demo/A/B query groups. Role exists solely to
construct context examples offline. Rule validation dedups source groups.
New ATIS and ParTUT held data read after admission frozen; EWT lexical and
whole token sequence overlap excluded. Multi-token outputs allowed.
"""
import argparse,json,collections,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_multitoken_leaf_operator import pairs
from .benchmark_hmt2_held_morphology import SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .opaque_byte_codec import build_codec
from .anonymous_edit_catalog import AnonymousEditCatalog
from .qualified_anonymous_edit import RuleEvidence,select,qualify,predict,qualify_hierarchical,predict_hierarchical
EXTERNAL={'atis':('train','de10d45dd7fc2517b39ae8df074f78ebaea3fd42aeccc0d059b5d42cec6ef118'),'partut':('train','c1bdbedbb3c8240d7f95feb4a6bbb87b4483d63cf63647efe69bcecab1bc9983')}

EXTERNAL_HIER={'lines':('train','52df1b302a462fc4fe57b07ac00087400e9099a412d29db0e1d8bb63d2e08462'),'gentle':('test','42d12cdef99bcd3160a3241ba1811fe9e7fd4b37a77f9b9e8c2852f04d69f3fa')}
def H(x):return hashlib.sha256(repr(x).encode()).hexdigest()
def run(seed,assets,hierarchical=False):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);codec=build_codec(enc)
    rows={s:pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,SHA[s])for s in SHA};known_lemma={l for rr in rows.values()for _,l,x,y in rr};known_seq={i for rr in rows.values()for _,l,x,y in rr for i in(x,y)}
    theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);ul=set();us=set();ub=set();panels={};addr_cache={}
    def addr(seq):
        if seq not in addr_cache:addr_cache[seq]=b''.join(h._canonical_bins(enc._token_bins(t).detach().cpu().numpy()).tobytes()for t in seq)
        return addr_cache[seq]
    def collect(data,salt,limit,ul,us,ub):
        result=collections.defaultdict(list);n=0
        for role,l,x,y in sorted(data,key=lambda q:H((salt,q))):
            a,b=codec.expand(x),codec.expand(y);p,q=addr(x),addr(y)
            if l in ul or x in us or y in us or x==y or a==b or p==q or p in ub or q in ub or codec.collapse(a)!=x or codec.collapse(b)!=y:continue
            ul.add(l);us.update((x,y));ub.update((p,q));result[role].append((a,b,x,y));n+=1
            if n==limit:break
        return result
    # Entire EWT test panel reserved before FIT, not used to build catalog.
    for name,src,limit in [('policy','test',1200),('cal','dev',600),('protected','train',600),('fit','train',1800)]:panels[name]=collect(rows[src],(seed,name),limit,ul,us,ub)
    pooled=[tuple((a,b)for rr in panels[n].values()for a,b,x,y in rr)for n in ('fit','cal','protected')];catalog=AnonymousEditCatalog(*pooled);demo={};qa={};qb={}
    for role,rr in panels['policy'].items():
        n=len(rr);j=n//3;k=2*n//3
        if min(j,k-j,n-k)>=3:demo[role]=rr[:j];qa[role]=rr[j:k];qb[role]=rr[k:]
    episodes={};evalA=[];evalB=[]
    for role,rr in demo.items():
        ee=[]
        for i in range(8):
            a,b=(rr[j][:2]for j in rng.choice(len(rr),2,replace=False));ee.append(catalog.bind((a,b)))
        episodes[role]=ee
        for rows,out in ((qa[role],evalA),(qb[role],evalB)):
            for a,b,x,y in rows:
                for ep in ee:
                    r,p=select(catalog,ep,a)
                    if r is not None:out.append(RuleEvidence(r,H((x,y)),p==b))
    admission=qualify(evalA,evalB,min_support=3);hier=qualify_hierarchical(evalA,evalB) if hierarchical else None;result={}
    for src,(split,sha) in (EXTERNAL_HIER if hierarchical else EXTERNAL).items():
        rr=pairs(assets/f'ud-{src}/en_{src}-ud-{split}.conllu',enc,sha);query=collect([r for r in rr if r[0]in episodes and r[1]not in known_lemma and r[2]not in known_seq and r[3]not in known_seq],src,100000,set(ul),set(us),set(ub));stats={}
        for role,data in query.items():
            stat={m:{k:dict(n=0,coverage=0,exact=0,wrong=0)for k in('single','multi')}for m in(('raw','qualified','mixed','hierarchical') if hierarchical else ('raw','qualified','mixed'))};uniq=set();exactuniq=set();other=[row for r,z in demo.items()if r!=role for row in z]
            mixed=[catalog.bind((demo[role][int(rng.integers(len(demo[role])))][:2],other[int(rng.integers(len(other)))][:2]))for _ in range(8)]if other else []
            for ep,bad in zip(episodes[role],mixed):
                for a,b,x,y in data:
                    k='multi'if max(len(x),len(y))>1 else'single';rule,raw=select(catalog,ep,a);gated=predict(catalog,ep,a,admission);wrong=predict(catalog,bad,a,admission)
                    choices=[('raw',raw),('qualified',gated),('mixed',wrong)]
                    if hierarchical:choices.append(('hierarchical',predict_hierarchical(catalog,ep,a,hier)))
                    for m,z in choices:
                        g=stat[m][k];g['n']+=1
                        if z is None:continue
                        g['coverage']+=1;out=codec.collapse(z);ok=addr(out)==addr(y);g['exact']+=ok;g['wrong']+=not ok
                        if m=='qualified':w=H((src,role,x,y));uniq.add(w);exactuniq.update((w,)if ok else())
            stats[role]=dict(unique=len(data),modes=stat,witness=sorted(uniq),exact_witness=sorted(exactuniq))
        result[src]=dict(unique=sum(map(len,query.values())),roles=stats)
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
    return dict(seed=seed,catalog_rules=len(catalog.rules),validation_A_groups=len({r.group for r in evalA}),validation_B_groups=len({r.group for r in evalB}),qualified_rules=len(admission.qualified),qualified_families=len(hier.families) if hierarchical else 0,external=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--hierarchical',action='store_true');args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (range(439101,439161,10) if args.hierarchical else range(437101,437161,10)):
        r=run(seed,args.assets,args.hierarchical);out.append(r);print(seed,r['qualified_rules'],{s:{m:(sum(q['modes'][m][g]['coverage']for q in v['roles'].values()for g in('single','multi')),sum(q['modes'][m][g]['exact']for q in v['roles'].values()for g in('single','multi')))for m in(('raw','qualified','mixed','hierarchical') if args.hierarchical else ('raw','qualified','mixed'))}for s,v in r['external'].items()},flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==6,scope='anonymous operation with disjoint applicability episode groups and new held corpus families, full multi-piece task; no role ID to model, no semantic generation',source_sha=(EXTERNAL_HIER if args.hierarchical else EXTERNAL),hierarchical=args.hierarchical,panels=out),indent=2,sort_keys=True)+'\n')
