"""M149 external text-only acquired M -> independently witnessed WISDM cue.
Each word of a phrase enters through actual native BPE64 navigation, then
a context field is bundled in a richer vector. No activity labels train
the corpus geometry; authored phrase association on SUPPORT recordings
only. Strict CAL and OOD-only policy separated, HELD outcomes never gate.
"""
import argparse,json,re
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_corpus_hdc_geometry import source,codes,WIKI_SHA,SIM_SHA,WIKI_URL,WORD
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .corpus_context_bank import Packet,ContextBank
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters
from .physical_domain_inventory import build_geometry,empty,add
from .prepared_physical_domains import DomainAuthority
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD
from .local_dendritic_intervention import unit
STOP=set('a an the in on at to from by of with for and or as into your some around without down up along using keep continue'.split())
def prepare(assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));native=Native(assets,148101)
    keys=np.asarray([feature(native.views(tuple(native.ids(w))),'position_map') for w in vocab],dtype=np.float64)
    fit=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[:314]]
    support=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[314:-16]]
    # M147 selected 256D bag for downstream independent physical test;
    # all text-only parameters frozen before reading WISDM outcomes.
    bank=ContextBank(keys,codes(n,256,147256),fit,support,radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);p=bank.pin()
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD))
    tokens={q:tuple(w for w in WORD.findall(q.lower()) if w not in STOP) for q in phrases}
    words=sorted(set(w for z in tokens.values() for w in z));fields={}
    for w in words:
        cue=feature(native.views(tuple(native.ids(w))),'position_map');r=bank.admit(cue,expected_pin=p)
        if r is not None:
            v=bank.resolve(r,cue,expected_pin=p);assert v is not None;fields[w]=unit(v)
    # Matched qualified word count, shuffled field assignment (not rotation).
    known=sorted(fields);shuffled=dict(zip(known,[fields[known[i]] for i in np.random.default_rng(149101).permutation(len(known))]))
    rr=np.random.default_rng(149102);maps=[(rr.permutation(256),rr.choice((-1,1),size=256)) for _ in range(8)]
    def combine(q,mode):
        vals=[]
        for i,w in enumerate(tokens[q]):
            f=(shuffled if mode=='sham' else fields).get(w)
            if f is None:continue
            if mode=='ordered':ixx,sign=maps[min(i,7)];f=f[ixx]*sign
            # fixed corpus frequency weight; no activity or held outcome
            wt=min(4.,max(.5,np.log1p(1000/max(counts.get(w,1),1))))
            vals.append(wt*f)
        if not vals or np.linalg.norm(np.sum(vals,axis=0))<1e-12:return None
        return unit(np.sum(vals,axis=0))
    native_features={q:np.asarray(feature(native.views(tuple(native.ids(q))),'position_map')) for q in phrases};bpetokens={q:set(native.ids(q)) for q in phrases}
    reps={m:{q:combine(q,m) for q in phrases} for m in ('bag','ordered','sham')}
    reps['native']=native_features
    reps['mixed']={q:None if reps['bag'][q] is None else np.concatenate((native_features[q],reps['bag'][q]))/np.sqrt(2.) for q in phrases}
    assert native.pins()==native.initial and p==bank.pin()
    return reps,bpetokens,dict(phrases=len(phrases),content_words=len(words),qualified_words=len(fields),phrase_coverage={m:sum(v is not None for v in z.values()) for m,z in reps.items()},synonym_coverage=sum(reps['bag'][v[6]] is not None for v in FORMS.values()),native_weights_frozen=True)

def run(seed,cache,users,reps,bpetokens):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:26],'support':u[26:34],'held':u[34:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return x,y,[sha256(f'{WISDM_SHA}:{p}:{a}:paired-window'.encode()).hexdigest() for p,a in rows],[str(p) for p,a in rows],[a for p,a in rows]
    x,y,fs,fg,_=pack('fit');a,b,cs,cg,cc=pack('cal');s,t,ss,sg,sc=pack('support');h,j,hs,hg,hc=pack('held')
    model=fit_embedding(x,y,fg,'pair',seed=seed);_,d,k,c,_,_=choose_clusters(model,x,y,a,b,cg,seed)
    geom=build_geometry(WISDM_SHA,fs,fg,model,d,c,zip(cs,cg,a,b));gp=geom.digest();o=empty(geom,gp);admitted=[]
    for source0,participant,x0,y0,code in zip(ss,sg,s,t,sc):
        out=add(geom,o,source0,participant,x0,y0,expected_geometry=gp,expected_owner=o.digest())
        if out is not None:o=out;admitted.append((source0,code))
    op=o.digest();da=DomainAuthority(geom,o,expected_geometry=gp,expected_owner=op);dp=da.pin()
    ca=[da.admit(x0,y0,expected_pin=dp) for x0,y0 in zip(a,b)];he=[da.admit(x0,y0,expected_pin=dp) for x0,y0 in zip(h,j)]
    observed=[]
    for i,(source0,code) in enumerate(admitted):
        z=next(v for v in o.observations if v.source==source0)
        if o.field(z.domain) is not None:observed.append((FORMS[code][i%3],z.domain))
    results={}
    for mode in ('native','token','bag','ordered','mixed','sham'):
        rows=[(p,z) for p,z in observed if mode=='token' or reps[mode][p] is not None]
        if not rows:continue
        X=None if mode=='token' else np.stack([reps[mode][p] for p,z in rows]);D=np.asarray([z for p,z in rows])
        def pred(q):
            if mode=='token':v=np.asarray([len(bpetokens[q]&bpetokens[p])/max(len(bpetokens[q]|bpetokens[p]),1) for p,z in rows])
            else:
                x=reps[mode][q]
                if x is None:return None
                v=X@x
            top=float(v.max());w=np.exp((v-top)/.05);mass=np.bincount(D,weights=w,minlength=k);rank=np.argsort(-mass,kind='stable');rank=[int(z) for z in rank if mass[z]>0];return top,rank[:3]
        cal=[(pred(FORMS[code][ix]),r) for code,r in zip(cc,ca) for ix in (3,4)]
        bad=[pred(q) for q in CAL_BAD];tops=[z[0] for z in bad if z is not None];ood=min(1.,float(np.nextafter(max(tops),np.inf))) if tops else 1.
        wrong=[z[0] for z,r in cal if z is not None and (r is None or r.domain not in z[1])]
        strict=max(ood,float(np.nextafter(max(wrong),np.inf))) if wrong else ood
        measures={}
        for policy,th in (('ungated',-2.),('ood',ood),('strict',strict)):
            by={}
            for name,ix in (('seen',0),('anchor',5),('synonym',6)):
                accepted=covered=wrong0=phys_unknown=top1=0
                for code,r in zip(hc,he):
                    z=pred(FORMS[code][ix])
                    if z is None or z[0]<th:continue
                    accepted+=1
                    if r is None:phys_unknown+=1
                    elif r.domain in z[1]:covered+=1;top1+=int(r.domain==z[1][0])
                    else:wrong0+=1
                by[name]=dict(total=len(hc),accepted=accepted,covered=covered,wrong=wrong0,physical_unqualified=phys_unknown,top1=top1)
            measures[policy]=dict(threshold=th,held_ood=sum(z is not None and z[0]>=th for z in map(pred,HELD_BAD)),metrics=by)
        results[mode]=dict(support=len(rows),policies=measures)
    return dict(seed=seed,dim=d,k=k,physical_held_qualified=sum(z is not None for z in he),results=results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();reps,tokens,info=prepare(a.assets);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=[]
    for seed in (128101,128111,128121):
        z=run(seed,cache,users,reps,tokens);out.append(z);print(seed,z['physical_held_qualified'],flush=True)
        a.out.write_text(json.dumps(dict(scope='corpus acquired M through native word cues, richer phrase bundle, independent physically witnessed support, held synonym audit',sources=[WIKI_URL,'https://doi.org/10.24432/C5HK59','https://aclanthology.org/Q15-1016/'],wiki_sha=WIKI_SHA,wisdm_sha=WISDM_SHA,assets=ASSETS,geometry=info,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
