"""CPU experiment with independent synthetic owners and source-equivalent controls."""
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
from pathlib import Path
import json
import numpy as np
from .affine_capacity import AffineMemory
from .body import KnowledgeBody
from .bound_world import world, record, read_packet, HOME, draws
from .contract import Query, encode
from .joint import factual
from .superposition import Memory, Slot, _probe, address, values, TOL
from .hybrid_pages import HybridMemory,_digest

SEEDS=(17383,17389,17401)
N=36

def make(seed):
    states=draws(seed,N)
    body=KnowledgeBody('hybrid-panel', [*states, 'new','sensor'],{'sense':('agent','patient')},deep_limit=4096)
    places={who:('lab', ['north','south','east'][int(who.split('-')[1])%3],7) for who in states}
    receipts={who:record(body,'obs-'+who,who,state,place=places[who]) for who,state in states.items()}
    return body,states,places,receipts

def key(who,place):return address(Query.parse(read_packet(who,place=place)))

def flat(body,keys):
    fields={}
    for k in keys:
        f=factual(body,_probe(k))
        if f.paired.rows:fields[k]=f.paired
    return fields

class FlatMemory:
    """Strong direct typed address control with the same source pin checks."""
    def __init__(self,body,keys):
        self.body=body;self.epoch=body._atlas.epoch;self.rows={}
        for k in keys:
            f=factual(body,_probe(k))
            if f.paired.rows:
                self.rows[k]=(Slot.from_facts(k,f),f.paired)
    def recover(self,k):
        if self.epoch!=self.body._atlas.epoch:return 'stale',None
        if k not in self.rows:return 'missing',None
        slot,field=self.rows[k];f=factual(self.body,_probe(k))
        if self.epoch!=self.body._atlas.epoch or Slot.from_facts(k,f)!=slot or not f.paired.rows or np.max(np.abs(values(field)-values(f.paired)))>TOL:return 'interference',None
        return 'recovered',field
    def allocation(self):
        return dict(payload=sum(values(v).nbytes for _,v in self.rows.values()),directory=len(encode([(s.key,hex(s.mask),s.proof) for s,_ in self.rows.values()])),generation_and_epoch=8)

def assess(m,expected,keys):
    result={'correct':0,'wrong':0,'refused':0,'negative_correct':0,'negative_wrong':0}
    times=[]
    for k in keys:
        t=perf_counter()
        status,field=m.recover(k)
        times.append(perf_counter()-t)
        if k not in expected:
            result['negative_correct' if field is None else 'negative_wrong']+=1
        elif field is None:result['refused']+=1
        elif field.mask==expected[k].mask and np.max(np.abs(values(field)-values(expected[k])))<=TOL:result['correct']+=1
        else:result['wrong']+=1
    result['median_ms']=float(np.median(times)*1000)
    result['p95_ms']=float(np.percentile(times,95)*1000)
    return result

def pages(m):return m.blocks if hasattr(m,'blocks') else m.pages

def stats(m):
    a=m.allocation()
    p=pages(m)
    a['max_condition']=max(float(np.linalg.cond(x.design(m.seed))) for x in p if hasattr(x,'design')) if any(hasattr(x,'design') for x in p) else None
    a['mode_counts']={mode:sum(getattr(x,'mode','bound')==mode for x in p) for mode in ('bound','hybrid')}
    return a

def run(seed,width):
    b,states,places,receipts=make(seed)
    keys=[key(who,places[who]) for who in sorted(states)]
    missing=key('new',HOME)
    wrong=key('held-0',('lab','wrong',7))
    reverse=tuple((*keys[0][:4], 'patient',keys[0][5],'agent'))
    probes=keys+[missing,wrong,reverse]
    expected=flat(b,probes)
    t=perf_counter();fc=FlatMemory(b,probes);flat_result={"build_ms":(perf_counter()-t)*1000,"initial":assess(fc,expected,probes),"initial_alloc":fc.allocation()}
    # Flat exact address oracle charges identical slot metadata + decoded FP64 values.
    flat_payload=sum(values(f).nbytes for f in expected.values())
    # Existing HKB admission cap is 75%. Dense affine is stronger capacity control.
    modes={'stock':lambda:Memory.acquire(b,('sense',),width=width,seed=seed), 'hybrid75':lambda:HybridMemory.acquire(b,('sense',),width=width,seed=seed,load_fraction=.75), 'hybrid90':lambda:HybridMemory.acquire(b,('sense',),width=width,seed=seed,load_fraction=.90),'domain_bound':lambda:HybridMemory.acquire(b,('sense',),width=width,seed=seed,load_fraction=.75,geometry_mode='bound'),'affine_dense':lambda:AffineMemory.acquire(b,('sense',),width=width,seed=seed,mode='dense')}
    models={};results={}
    for name,create in modes.items():
        t=perf_counter();m=create();elapsed=perf_counter()-t; models[name]=m
        results[name]={'build_ms':elapsed*1000,'initial':assess(m,expected,probes),'initial_alloc':stats(m)}
    # Correct exactly one source-bound record; append new context; both old
    # source receipts replaced before read to avoid ambiguous evidence.
    who='held-0'; places['new']=HOME
    newstate={i:tuple(reversed(p)) for i,p in states[who].items()}
    record(b,'obs-'+who,who,newstate,revision=1,place=places[who])
    record(b,'obs-new','new',states['held-1'],place=HOME)
    assert all(m.recover(keys[0])[0]=='stale' for m in models.values())
    expected2=flat(b,probes)
    t=perf_counter();fc=FlatMemory(b,probes);flat_result.update(update_ms=(perf_counter()-t)*1000,updated=assess(fc,expected2,probes),update_alloc=fc.allocation())
    for name,m in models.items():
        t=perf_counter();n=m.refresh();elapsed=perf_counter()-t
        r=results[name];r['update_ms']=elapsed*1000;r['same_page_objects']=sum(any(p is q for q in pages(m)) for p in pages(n));r['update_alloc']=stats(n);r['updated']=assess(n,expected2,probes);models[name]=n
    # Revoke both witnesses of a different observed fact.
    for r in receipts['held-1']:b.revoke(r)
    expected3=flat(b,probes)
    fc=FlatMemory(b,probes);flat_result.update(revoked=assess(fc,expected3,probes),revoked_alloc=fc.allocation())
    for name,m in models.items():
        n=m.refresh();results[name]['revoked']=assess(n,expected3,probes);models[name]=n
    return dict(seed=seed,width=width,flat=flat_result,results=results)


def main():
    out=[run(seed,width) for width in (256,512) for seed in SEEDS]
    target=Path(__file__).with_name('hybrid_results.json');target.write_text(json.dumps(out,indent=2)+'\n')
    for width in (256,512):
        cohort=[r for r in out if r['width']==width]
        for name in cohort[0]['results']:
            rows=[r['results'][name] for r in cohort]
            print(width,name,'correct',sum(x[s]['correct'] for x in rows for s in ('initial','updated','revoked')),'wrong',sum(x[s]['wrong']+x[s]['negative_wrong'] for x in rows for s in ('initial','updated','revoked')),'pages',[x['initial_alloc'].get('pages',x['initial_alloc'].get('blocks')) for x in rows],'reuse',[x['same_page_objects'] for x in rows])

if __name__=='__main__':main()
