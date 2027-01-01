"""Fresh-world compression/correction panel. Every codec sees identical slots."""
import json
from time import perf_counter
from pathlib import Path
from collections import Counter
import tracemalloc
import numpy as np
from .body import KnowledgeBody
from .bound_world import record
from .hybrid_benchmark import key
from .joint import factual
from .superposition import Slot,_probe,values
from .compact_hybrid import CompactPage,MODES,NAMES,GEOMETRY,RAW

SEEDS=(21101,21107,21113)
def make(seed,regime,width):
    rng=np.random.default_rng(seed)
    ids=[f'datum-{i:02}' for i in range(18)]
    body=KnowledgeBody('compact-'+regime,ids+['sensor'],{'sense':('agent','patient')})
    states={};places={};receipts={}
    for i,who in enumerate(ids):
        mask=[1,3,7,9,13,16][i%6] if width==256 else [1,4,11,15,21,30][i%6]
        indices=np.arange(mask) if regime=='correlated' else rng.choice(64,mask,replace=False)
        if regime=='correlated':state={int(j):tuple((np.array([6,12,24])[rng.permutation(3)])/42.) for j in indices}
        elif regime=='sparse':state={int(j):tuple(map(float,np.eye(3)[i%3])) for j in indices}
        else:state={int(j):tuple(map(float,rng.dirichlet(np.ones(3)))) for j in indices}
        place=('lab',f'page-{i//3}',7);states[who]=state;places[who]=place
        receipts[who]=record(body,'obs-'+who,who,state,place=place)
    return body,states,places,receipts

def slots_at(body,who,places):
    found=[]
    for w in who:
        k=key(w,places[w]);f=factual(body,_probe(k))
        if f.paired.rows:found.append(Slot.from_facts(k,f))
    return tuple(found)

def fit(body,slots,width,seed,geo,policy):
    t=perf_counter();m=CompactPage.capture(body,slots,width,seed,geo,policy);elapsed=(perf_counter()-t)*1e3
    return m,elapsed

def eval_page(page,body):
    t=perf_counter();status,found=page.recover();read=(perf_counter()-t)*1e3
    err=None;facets=0
    if status=='recovered':
        errors=[]
        for s in page.slots:
            truth=factual(body,_probe(s.key)).paired
            assert tuple((i,l) for i,l,_ in found[s.key].rows)==tuple((i,l) for i,l,_ in truth.rows)
            errors.append(float(np.max(np.abs(values(truth)-values(found[s.key])))));facets+=s.mask.bit_count()
        err=max(errors);assert err<=1e-8
    return dict(status=status,read_ms=read,facets=facets,error=err,allocation=page.allocation(),mode=NAMES[page.mode])

def run(seed,regime,width):
    body,states,places,receipts=make(seed,regime,width);ids=list(states);groups=[ids[i:i+3] for i in range(0,len(ids),3)]
    # Split using raw conditioned geometry only; every arm sees the same pages.
    def split(who):
        slots=slots_at(body,who,places)
        if all(CompactPage.capture(body,slots,width,seed,g,RAW) is not None for g in ('hybrid','bound')):return [who]
        assert len(who)>1
        cut=len(who)//2;return split(who[:cut])+split(who[cut:])
    groups=[part for group in groups for part in split(group)]
    result={};models={}
    for geo in GEOMETRY:
        for policy in (*MODES,'adaptive'):
            name=f'{geo}:{NAMES.get(policy,policy)}';result[name]=[];models[name]=[]
            # Fixed same group of slots for all codecs and phases.
            for who in groups:
                s=slots_at(body,who,places);m,ms=fit(body,s,width,seed,geo,policy)
                result[name].append(dict(build_ms=ms,status='acquire_refused',facets=sum(x.mask.bit_count() for x in s)) if m is None else dict(build_ms=ms,**eval_page(m,body)))
                models[name].append(m)
    # Mutations affect only distinct physical pages. Prior page must refuse;
    # previously unrelated pages must remain source-qualified without rebuild.
    target=ids[1];state={j:(p[1],p[2],p[0]) for j,p in states[target].items()}
    record(body,'obs-'+target,target,state,revision=1,place=places[target])
    for receipt in receipts[ids[4]]:body.revoke(receipt)
    local=[]
    for name,pages in models.items():
        geo,policy=name.split(':');policy=next((k for k,v in NAMES.items() if v==policy),policy)
        for i,old in enumerate(pages):
            if old is None:continue
            prev=old.recover()[0]
            affected=target in groups[i] or ids[4] in groups[i]
            assert prev==('source_mismatch' if affected else 'recovered'),(name,i,prev)
            if affected:
                slots=slots_at(body,groups[i],places);m,ms=fit(body,slots,width,seed,geo,policy) if slots else (None,0.)
                new=dict(status='acquire_refused',build_ms=ms) if m is None else dict(build_ms=ms,**eval_page(m,body))
            else:new=dict(reused=True,**eval_page(old,body))
            local.append(dict(name=name,page=i,prior=prev,new=new))
    # Python/NumPy traced peak includes solver arrays; per-call peak, not RSS.
    peaks={}
    for geo in GEOMETRY:
        page=models[geo+':adaptive'][-1]
        if page:
            s=slots_at(body,groups[-1],places)
            tracemalloc.start();m,_=fit(body,s,width,seed,geo,'adaptive');_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            tracemalloc.start();m.recover();_,rpeak=tracemalloc.get_traced_memory();tracemalloc.stop()
            peaks[geo]={'build_peak_bytes':peak,'read_peak_bytes':rpeak}
    return dict(seed=seed,regime=regime,width=width,groups=groups,owner_journal_bytes=len(body.dumps()),initial=result,local=local,working=peaks)

def main():
    out=[];target=Path(__file__).with_name('compact_hybrid_results.json')
    for seed in SEEDS:
        for regime in ('correlated','sparse','entropy'):
            for width in (256,512):
                r=run(seed,regime,width);out.append(r);target.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
                print(seed,regime,width,[(k,sum(x.get('allocation',{}).get('total',0) for x in v),sum(x['status']=='recovered' for x in v)) for k,v in r['initial'].items()],flush=True)
if __name__=='__main__':main()
