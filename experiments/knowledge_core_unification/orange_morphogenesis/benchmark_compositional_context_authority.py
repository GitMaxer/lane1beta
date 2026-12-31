"""M152 evidence-qualified phrase hypotheses backed by live textual M.
No activity identity in cue query. Actual source observations bind a
distributed phrase field to witnessed physical region. Test completely
unobserved phrases, stale generations, real source swap and physical revoke.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_corpus_hdc_geometry import source,codes,WIKI_SHA,WIKI_URL,WORD
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .corpus_context_bank import Packet,ContextBank
from .compositional_context_authority import ContextComposer,CompositionalAuthority
from .benchmark_corpus_physical_cue_transfer import STOP
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters
from .physical_domain_inventory import build_geometry,empty,add
from .prepared_physical_domains import DomainAuthority
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD

def prepare_corpus(assets,native_seed=148101,swap=False):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));native=Native(assets,native_seed)
    keys=np.asarray([feature(native.views(tuple(native.ids(w))),'position_map') for w in vocab],dtype=np.float64)
    fit=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[:314]]
    support=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[314:-16]]
    new=Packet.observe(f'{WIKI_SHA}:article:{int(per[-16])}',encoded[int(per[-16])])
    old=max(support,key=lambda p:(sum(map(len,p.rows)),p.source))
    # Weight calibration from actual FIT source tokens only, separate
    # from current support and WISDM cues.
    f=np.zeros(n,dtype=np.int64)
    for p in fit:
        for row in p.rows:
            v=np.asarray(row);v=v[v>=0];f+=np.bincount(v,minlength=n)
    weights=np.clip(np.log1p(1000/np.maximum(f,1)),.5,4.)
    if swap:support=[p for p in support if p.source!=old.source]+[new]
    bank=ContextBank(keys,codes(n,256,147256),fit,support,radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);comp=ContextComposer(bank,weights)
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD))
    cues={q:tuple(np.asarray(feature(native.views(tuple(native.ids(w))),'position_map')) for w in WORD.findall(q.lower()) if w not in STOP) for q in phrases}
    native64={q:np.asarray(feature(native.views(tuple(native.ids(q))),'position_map')) for q in phrases}
    assert native.pins()==native.initial
    return bank,comp,old,new,cues,native64

def physical(seed,cache,users,comp,cues,native64):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:26],'support':u[26:34],'held':u[34:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return x,y,[sha256(f'{WISDM_SHA}:{p}:{a}:paired-window'.encode()).hexdigest() for p,a in rows],[str(p) for p,a in rows],[a for p,a in rows]
    x,y,fs,fg,_=pack('fit');a,b,cs,cg,cc=pack('cal');s,t,ss,sg,sc=pack('support');h,j,hs,hg,hc=pack('held')
    model=fit_embedding(x,y,fg,'pair',seed=seed);_,d,k,c,_,_=choose_clusters(model,x,y,a,b,cg,seed)
    geom=build_geometry(WISDM_SHA,fs,fg,model,d,c,zip(cs,cg,a,b));gp=geom.digest();o=empty(geom,gp);admitted=[]
    for source0,participant,x0,y0,code in zip(ss,sg,s,t,sc):
        out=add(geom,o,source0,participant,x0,y0,expected_geometry=gp,expected_owner=o.digest())
        if out is not None:o=out;admitted.append((source0,code,x0,y0))
    op=o.digest();da=DomainAuthority(geom,o,expected_geometry=gp,expected_owner=op);dp=da.pin()
    obs=[];teacher=[]
    for i,(source0,code,x0,y0) in enumerate(admitted):
        p=FORMS[code][i%3];obs.append((source0,x0,y0,cues[p]))
        r=da.witness(source0,x0,y0,expected_pin=dp)
        if r is not None:teacher.append(dict(cue=native64[p],field=np.asarray(r.field),teacher=(x0+y0)*.5))
    auth=CompositionalAuthority(comp,da,obs)
    cal=[(FORMS[code][i],x0,y0) for code,x0,y0 in zip(cc,a,b) for i in (3,4)]
    held=[dict(name=label,phrase=FORMS[code][i],x=x0,y=y0,teacher=(x0+y0)*.5,cue=native64[FORMS[code][i]],word_cues=cues[FORMS[code][i]]) for code,x0,y0 in zip(hc,h,j) for label,i in (('seen',0),('anchor',5),('synonym',6))]
    return auth,da,cal,held,obs,teacher

def policy(auth,cues):
    full=dict(min_support=-1.,temp=.05,max_candidates=3);p=auth.pin();bad=[auth.query(cues[q],expected_pin=p,**full) for q in CAL_BAD];top=[z.support for z in bad if z is not None]
    gate=max(top) if top else -1.
    return None if gate>=1. else dict(full,min_support=float(np.nextafter(gate,np.inf)))

def audit(auth,da,held,cues,pol):
    p=auth.pin();dp=da.pin();out={};live=[]
    for row in held:
        r=da.admit(row['x'],row['y'],expected_pin=dp);q=auth.query(row['word_cues'],expected_pin=p,**pol) if pol is not None else None
        zz=out.setdefault(row['name'],dict(total=0,physical=0,candidate=0,joint=0,wrong_candidate=0,physical_unqualified=0));zz['total']+=1;zz['physical']+=int(r is not None);zz['candidate']+=int(q is not None)
        if q is None:continue
        if r is None:zz['physical_unqualified']+=1;continue
        field=auth.qualify(q,row['word_cues'],r,row['x'],row['y'],expected_pin=p)
        if field is None:zz['wrong_candidate']+=1;continue
        zz['joint']+=1;live.append((row,q,r,np.asarray(field)))
    negative=sum(auth.query(cues[x],expected_pin=p,**pol) is not None for x in HELD_BAD) if pol is not None else 0
    return out,negative,live

def run(assets):
    bank,comp,old,new,cues,native64=prepare_corpus(assets);cache,users=read_cache(assets/'wisdm'/'views.npz');prepared=[];panels=[]
    for seed in (128101,128111,128121):
        au,da,cal,held,obs,teacher=physical(seed,cache,users,comp,cues,native64);pol=policy(au,cues);before,ood,live=audit(au,da,held,cues,pol)
        prepared.append((seed,au,da,cal,held,obs,teacher,pol,before,ood,live));print(seed,'before',before,flush=True)
    bank.replace(old.source,new,expected_pin=bank.pin(),expected_old=old.pin)
    for seed,au,da,cal,held,obs,teacher,pol,before,ood,live in prepared:
        stale=0
        for row,q,r,f in live:
            assert au.qualify(q,row['word_cues'],r,row['x'],row['y'],expected_pin=q.pin) is None;stale+=1
        au.refresh(expected_pin=au.pin());fresh,ood2,live2=audit(au,da,held,cues,pol)
        # Compare same fixed HELD pair and cue (not policy refit) before/after.
        d0={id(row):(q,r,f) for row,q,r,f in live};d1={id(row):(q,r,f) for row,q,r,f in live2};shared=set(d0)&set(d1)
        same=sum(np.array_equal(d0[i][2],d1[i][2]) for i in shared);assert same==len(shared)
        new_qual=len(set(d1)-set(d0));lost=len(set(d0)-set(d1));changed_phrase=sum(d0[i][0].phrase.field_pin!=d1[i][0].phrase.field_pin for i in shared)
        # A real physical observation revocation makes both candidate and
        # physical receipt stale; independent refreshed receipts only.
        source0=obs[0][0];da.revoke(source0,expected_pin=da.pin())
        stale2=0
        for row,q,r,f in live2:
            assert au.qualify(q,row['word_cues'],r,row['x'],row['y'],expected_pin=q.pin) is None;stale2+=1
        au.refresh(expected_pin=au.pin());after,ood3,live3=audit(au,da,held,cues,pol)
        panels.append(dict(seed=seed,policy=pol,before=before,ood_before=ood,after_corpus_swap=fresh,ood_after_corpus_swap=ood2,after_physical_revoke=after,ood_after_physical_revoke=ood3,stale_after_corpus_swap=stale,stale_after_physical_revoke=stale2,shared_field_exact=same,newly_qualified=new_qual,lost=lost,shared_phrase_field_changed=changed_phrase))
        print(seed,'after',panels[-1],flush=True)
    return dict(scope='source-current corpus phrase composition and joint physical corroboration, independent held synonym cues, two-owner lifecycle',sources=[WIKI_URL,'https://doi.org/10.24432/C5HK59'],wiki_sha=WIKI_SHA,wisdm_sha=WISDM_SHA,assets=ASSETS,old_corpus_tokens=sum(map(len,old.rows)),new_corpus_tokens=sum(map(len,new.rows)),panels=panels,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
