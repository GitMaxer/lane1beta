"""M162 typed semantic-pointers from observed public lexicographic sources.
WordNet 2025 is EXTERNAL witnessed knowledge, not unsupervised semantics.
Separate 20% synset holdout by immutable identifier. Neither held synonym
members nor held definitions enter learned fields. Human SimLex labels
only audit after model fixed. Direct shared observed synsets separated
from held-only lexical relations and other pairs.
"""
import argparse,json,zipfile
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from .benchmark_corpus_hdc_geometry import source,WORD,SIM_SHA,WIKI_SHA
OEWN_SHA='7d749f6e2c39e6970e4997839dcf6e42fd281f3c2fae0171d2192bae8cfa4b51'
OEWN_URL='https://en-word.net/static/english-wordnet-2025-json.zip'
REL=('hypernym','similar','domain_topic','mero_part','mero_substance','mero_member','entails','causes','attribute','also','antonym')
def run(assets):
    _,_,vocab,ix,_,sl=source(assets);vs=set(vocab);path=assets/'oewn'/'english-wordnet-2025-json.zip';assert sha256(path.read_bytes()).hexdigest()==OEWN_SHA
    syn={};sense={};ant=[]
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if f.startswith(('noun.','verb.','adj.','adv.')):
                for id0,s in json.load(z.open(f)).items():
                    syn[id0]=(tuple(w.lower() for w in s['members']),tuple(s['definition']),{k:tuple(s[k]) for k in REL if k in s})
            elif f.startswith('entries-'):
                for w,entry in json.load(z.open(f)).items():
                    for tag,e in entry.items():
                        for s in e.get('sense',[]):
                            sense[s['id']]=s['synset']
                            for other in s.get('antonym',[]):ant.append((s['id'],other))
    ids=sorted(syn);si={v:i for i,v in enumerate(ids)};fit={v for v in ids if int(sha256(v.encode()).hexdigest()[:8],16)%5!=0};held=set(ids)-fit
    antonyms=defaultdict(set)
    for a,b in ant:
        x,y=sense.get(a),sense.get(b)
        if x in fit and y in fit and x!=y:antonyms[x].add(y);antonyms[y].add(x)
    del sense,ant
    edges={}
    for id0 in fit:
        _,_,rs=syn[id0];r={k:tuple(sorted(set(x for x in v if x in si))) for k,v in rs.items()};r['antonym']=tuple(sorted(antonyms[id0]));edges[id0]={k:v for k,v in r.items() if v}
    # All source members used only to label evaluation strata, not to
    # construct held synset geometry or add a hidden lexical route.
    memberships=defaultdict(set);observed=defaultdict(list)
    for id0,(mem,gloss,rs) in syn.items():
        for w in set(mem)&vs:
            memberships[w].add(id0)
            if id0 in fit:observed[w].append(id0)
    # Exact typed relation memory and independent full synset competition.
    rng=np.random.default_rng(162101);samples=[]
    for lo,hi in ((1,3),(4,10),(11,100000)):
        cand=[v for v,r in edges.items() if lo<=sum(map(len,r.values()))<=hi]
        if cand:
            cand=sorted(cand);chosen=[cand[i] for i in rng.choice(len(cand),min(12,len(cand)),replace=False)]
            for v in chosen:
                for rel in sorted(edges[v])[:2]:samples.append((v,rel,lo,hi))
    retrieval={};semantic={}
    for dim in (256,512,1024):
        rand=np.random.default_rng(162000+dim)
        idcode=rand.integers(0,2,size=(len(ids),dim),dtype=np.int8);idcode*=2;idcode-=1
        roles={r:(rand.integers(0,2,size=dim,dtype=np.int8)*2-1).astype(np.int8) for r in REL};dec=[]
        for v,rel,lo,hi in samples:
            rs=edges[v];memory=np.zeros(dim,np.int32)
            for k,targets in rs.items():memory+=np.sum(idcode[[si[x] for x in targets]].astype(np.int32)*roles[k],axis=0,dtype=np.int32)
            targets=rs[rel];q=(memory*roles[rel]).astype(np.float32);scores=np.empty(len(ids),dtype=np.float32)
            for i in range(0,len(ids),8192):scores[i:i+8192]=idcode[i:i+8192].astype(np.float32)@q
            top=set(np.argpartition(scores,-len(targets))[-len(targets):].tolist());want={si[x] for x in targets}
            # One actually observed relation edge revoked; integer field
            # exact against independently rebuilt remaining edge memory.
            rem=targets[0];corrected=memory-idcode[si[rem]].astype(np.int32)*roles[rel];ref=np.zeros(dim,np.int32)
            for k,vv in rs.items():
                for x in vv:
                    if k==rel and x==rem:continue
                    ref+=idcode[si[x]].astype(np.int32)*roles[k]
            assert np.array_equal(corrected,ref)
            dec.append(dict(rel=rel,degree=sum(map(len,rs.values())),targets=len(want),hits=len(top&want),exact=top==want,withdraw_exact=True))
        retrieval[str(dim)]=dict(queries=len(dec),targets=sum(z['targets'] for z in dec),hits=sum(z['hits'] for z in dec),exact_sets=sum(z['exact'] for z in dec),withdraw_exact=sum(z['withdraw_exact'] for z in dec),by_degree={f'{lo}-{hi}':dict(queries=sum(lo<=z['degree']<=hi for z in dec),targets=sum(z['targets'] for z in dec if lo<=z['degree']<=hi),hits=sum(z['hits'] for z in dec if lo<=z['degree']<=hi)) for lo,hi in ((1,3),(4,10),(11,100000))})
        print(dim,retrieval[str(dim)],flush=True)
        if dim!=512:continue
        # Observed graph field encodes self and typed/unbound semantic
        # neighbors; signed antonyms are distinct from positive links.
        # Gloss uses independent random word context vectors. No membership
        # from HELD synsets when constructing any sense fields.
        relevant=sorted({x for v in observed.values() for x in v});fields={};glossfields={}
        stop={'a','an','the','of','to','in','on','by','for','and','or','with','as','is','be','from','that','which'}
        wordcode={}
        def word_vec(w):
            if w not in wordcode:
                if len(wordcode)>=8192:wordcode.pop(next(iter(wordcode)))
                s=int.from_bytes(sha256(w.encode()).digest()[:8],'little');wordcode[w]=(np.random.default_rng(s).integers(0,2,size=dim,dtype=np.int8)*2-1).astype(np.float32)
            return wordcode[w]
        def norm(x):return x/max(1e-12,float(np.linalg.norm(x)))
        for v in relevant:
            z=idcode[si[v]].astype(np.float32);r=edges[v];g=z.copy()
            for k,weight in [('hypernym',.8),('similar',.8),('also',.3),('attribute',.2),('antonym',-.8),('mero_part',.25),('mero_member',.25)]:
                targets=r.get(k,())
                if targets:g+=weight*np.sum(idcode[[si[t] for t in targets]].astype(np.float32),axis=0)/np.sqrt(len(targets))
            fields[v]=norm(g)
            # Definitions only on observed source synsets.
            tokens=[w for text in syn[v][1] for w in WORD.findall(text.lower()) if w not in stop];glossfields[v]=norm(np.sum([word_vec(w) for w in tokens],axis=0)) if tokens else np.zeros(dim,np.float32)
        rows=[]
        for row in sl:
            a,b=row['word1'],row['word2']
            if a not in vs or b not in vs:continue
            shared=memberships[a]&memberships[b];kind='direct_observed' if shared&fit else 'held_only_shared' if shared&held else 'other'
            if not observed[a] or not observed[b]:rows.append((kind,float(row['SimLex999']),None));continue
            x=np.stack([fields[v] for v in observed[a]]);y=np.stack([fields[v] for v in observed[b]]);u=np.stack([glossfields[v] for v in observed[a]]);w=np.stack([glossfields[v] for v in observed[b]])
            graph=x@y.T;gloss=u@w.T;mix=(graph+gloss)*.5
            rows.append((kind,float(row['SimLex999']),dict(graph_max=float(graph.max()),graph_mean=float(graph.mean()),gloss_max=float(gloss.max()),mixed_max=float(mix.max()),mixed_mean=float(mix.mean()))))
        for kind in ('all','direct_observed','held_only_shared','other'):
            z=[r for r in rows if kind=='all' or r[0]==kind];covered=[r for r in z if r[2] is not None];modes={}
            for mode in ('graph_max','graph_mean','gloss_max','mixed_max','mixed_mean'):
                v=float(spearmanr([q[1] for q in covered],[q[2][mode] for q in covered]).statistic) if len(covered)>=3 else None
                modes[mode]=v if v is not None and np.isfinite(v) else None
            semantic[kind]=dict(total=len(z),covered=len(covered),rho=modes)
        del fields,glossfields,wordcode
    return dict(scope='observed lexical graph typed HDC relation memory, withheld synset identity/definitions in semantic audit, source-level learning not unsupervised semantics',sources=[OEWN_URL,'https://fh295.github.io/simlex','https://doi.org/10.1111/cogs.12261'],oewn_sha=OEWN_SHA,simlex_sha=SIM_SHA,wiki_sha=WIKI_SHA,synsets=len(ids),observed_synsets=len(fit),held_synsets=len(held),observed_words=sum(bool(v) for v in observed.values()),semantic=semantic,retrieval=retrieval,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(z,flush=True)
