"""Detached feature-hash diagnostics; does not migrate native ontology state."""
from collections import Counter,defaultdict
import argparse,hashlib,itertools,json,math
import numpy as np
from ziwago.cortex.genesis_engine import EmergentOntologicalRoleDiscovery

def independent(feature,bins=2048):
    raw=f'{feature[0]}:{feature[1]}'.encode()
    return tuple(int.from_bytes(hashlib.blake2b(raw,person=f'ziw-role-{lane}'.encode(),digest_size=8).digest(),'little')%bins for lane in range(3))

def signed(feature,bins=2048):
    raw=f'{feature[0]}:{feature[1]}'.encode();result=[]
    for lane in range(3):
        value=int.from_bytes(hashlib.blake2b(raw,person=f'ziw-role-{lane}'.encode(),digest_size=8).digest(),'little')
        result.append((value%bins,1 if value>>63 else -1))
    return result

def sparse_native(sentences,stem=True):
    """Same native lexical scope, actual relative-context accumulation.
    Only full context identity vs first-five prefix changes.
    Returns explicit (offset,lexeme) counts.
    """
    o=EmergentOntologicalRoleDiscovery();p_strip=" .,!?;:'()[]{}"+chr(34)
    light_stop={"the","a","an","to","of","in","on","is","are","and","or","my","your","his","her","when"}
    rows=defaultdict(Counter)
    for sentence in sentences:
        w=[x.strip(p_strip).lower() for x in sentence.split() if x.strip(p_strip)]
        w=[x for x in w if len(x)>=3 and x not in light_stop]
        for i,t in enumerate(w):
            if t in o.FUNCTION_WORDS_ONLY:continue
            rows[t]  # native allocates even a zero-context word field
            for d in (-2,-1,1,2):
                j=i+d
                if 0<=j<len(w):
                    word=w[j][:5] if stem and len(w[j])>=6 else w[j]
                    rows[t][(d,word)]+=1.2*1.5
                    rows[t][(-1 if d<0 else 1,word)]+=.8*1.5
    return rows

def project(fields,kind,bins=2048):
    o=EmergentOntologicalRoleDiscovery(n_bins=bins);out={}
    for t,features in fields.items():
        vec=np.zeros(bins)
        for f,v in features.items():
            b=(o._ctx_token_bits(f[1],f[0]) if kind=='native' else independent(f,bins))
            for lane,idx in enumerate(b):
                sign=signed(f,bins)[lane][1] if kind=='signed' else 1
                vec[idx]+=v*sign
        out[t]=vec
    return out

def cos(a,b):
    if isinstance(a,Counter):
        n1=math.sqrt(sum(v*v for v in a.values()));n2=math.sqrt(sum(v*v for v in b.values()))
        return sum(v*b.get(k,0) for k,v in a.items())/(n1*n2) if n1*n2 else 0
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))) if np.linalg.norm(a)*np.linalg.norm(b) else 0.

def error_projection(fields,projections):
    pairs=list(itertools.combinations(sorted(fields),2))
    exact=np.array([cos(fields[a],fields[b]) for a,b in pairs])
    result={}
    for name,p in projections.items():
        vals=np.array([cos(p[a],p[b]) for a,b in pairs]);err=np.abs(vals-exact)
        result[name]=dict(pairs=len(pairs),mae=float(err.mean()),p95=float(np.quantile(err,.95)),max=float(err.max()),
                          disjoint_pairs=int((exact==0).sum()),disjoint_false_gt_034=int(((exact==0)&(vals>=.34)).sum()))
    return result

def native_parity(sentences,stem_fields):
    o=EmergentOntologicalRoleDiscovery()
    for s in sentences:o.observe_sentence_stdp(s,register_as_canonical=True,lr=1.5)
    native=project(stem_fields,'native')
    assert set(o.word_context_sdr)==set(native)
    maxerr=max(float(np.max(np.abs(o.word_context_sdr[t].numpy()-v))) for t,v in native.items())
    assert maxerr<1e-4
    return maxerr

def hash_stats(n=10000):
    o=EmergentOntologicalRoleDiscovery()
    features=[(d,f'context{i:05d}') for d in (-2,-1,1,2) for i in range(n//4)]
    result={}
    for label,fn in [('native',lambda f:o._ctx_token_bits(f[1],f[0])),('independent',independent)]:
        keys=[tuple(sorted(fn(f))) for f in features]
        counts=Counter(keys)
        result[label]=dict(features=len(features),unique_unordered_triples=len(counts),colliding_pairs=sum(v*(v-1)//2 for v in counts.values()),max_bucket=max(counts.values()),repeated_coordinate=sum(len(set(k))<3 for k in keys))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('receipts',nargs='+');a=p.parse_args()
    data=[]
    all_runs=[run for path in a.receipts for run in json.load(open(path))['runs']]
    for run in all_runs:
        texts=[v[k] for r in run['training'] for v in r['observed'] for k in ('prompt','response')]
        stem=sparse_native(texts,True);full=sparse_native(texts,False)
        n=project(stem,'native');i=project(stem,'independent');f=project(full,'independent');s=project(full,'signed')
        data.append(dict(seed=run['seed'],native_parity_max_abs=native_parity(texts,stem),words=len(stem),
                         projected_stem_vs_exact_stem=error_projection(stem,{'native':n,'independent':i}),
                         full_vs_exact_full=error_projection(full,{'native_stem':n,'independent_stem':i,'native_full':project(full,'native'),'independent_full':f,'signed_full':s})))
    # Disjoint controlled contexts that differ ONLY beyond five chars, not a corpus sample.
    stress=[]
    for i in range(128):
        stress.extend((f'context{i:05} target{i:05} detail{i:05}',f'context{i+128:05} variable{i:05} detail{i+128:05}'))
    stem=sparse_native(stress,True);full=sparse_native(stress,False)
    stress_stats=dict(words=len(stem),parity=native_parity(stress,stem),full=error_projection(full,{'native_stem':project(stem,'native'),'independent_stem':project(stem,'independent'),'native_full':project(full,'native'),'independent_full':project(full,'independent'),'signed_full':project(full,'signed')}))
    print(json.dumps(dict(hash_stats=hash_stats(),actual_accepted_data=data,controlled_stress=stress_stats),indent=2))
if __name__=='__main__':main()
