import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,record,HOME,ROLES
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.content_search import search as full,distance
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from ..y228.search import search as yellow,compile_plans
from ..y228.test_search import compare
SEEDS=(11159,11161,11171)


def timed(f,n=2):
    out=[];r=None
    for _ in range(n):t=time.perf_counter_ns();r=f();out.append((time.perf_counter_ns()-t)/1e6)
    return r,statistics.median(out)


def run():
    rows=[]
    for seed in SEEDS:
        for n in (192,):
            for dense in (False,True):
                w=world(seed,n)
                if dense:
                    rng=np.random.default_rng(seed+81)
                    for who in w.states:record(w.body,'obs-'+who,who,{i:tuple(map(float,rng.dirichlet(np.ones(3)))) for i in (8,9,17,27)},1)
                for width in (256,512):
                    m=Memory.acquire(w.body,('sense',),width=width,seed=seed);seal,ts=timed(lambda:SealedMemory(m),1);geo,tg=timed(lambda:SearchGeometry(seal),1);p,tp=timed(lambda:compile_plans(seal),1)
                    keys=sorted(s.key for page in m.pages for s in page.slots);table={k:factual(w.body,_probe(k)).paired for k in keys};cues=[]
                    for i in (0,len(keys)//2,len(keys)-1):
                        f=table[keys[i]];cues.extend([f,Field(tuple((j,lev,tuple(.9*np.array(q)+.1/3)) for j,lev,q in f.rows))])
                    for j,cue in enumerate(cues):
                        args=(HOME,'sense',*ROLES,cue);kw=dict(max_pages=256)
                        fs,tf=timed(lambda:full(m,*args,**kw));mb,tm=timed(lambda:bounded_search(seal,*args,**kw));sg,tgq=timed(lambda:bounded_search(seal,*args,geometry=geo,**kw));y,ty=timed(lambda:yellow(seal,p,*args,**kw))
                        assert compare(fs,mb.result) and compare(fs,sg.result) and compare(fs,y.result)
                        def flat():
                            hits=[]
                            for key,f in table.items():
                                score,coverage,_=distance(cue,f)
                                if coverage>=.5 and score is not None:hits.append((score,-coverage,key))
                            return sorted(hits)[:4]
                        f,ft=timed(flat);assert [h.address for h in fs.hits]==[a[2] for a in f]
                        np.testing.assert_allclose([h.distance for h in fs.hits],[a[0] for a in f],atol=1e-10,rtol=0)
                        rows.append(dict(seed=seed,n=n,dense=dense,width=width,query=j,full_ms=tf,meta_ms=tm,scalar_ms=tgq,yellow_ms=ty,flat_ms=ft,full_pages=fs.decoded_pages,meta_pages=mb.result.decoded_pages,scalar_pages=sg.result.decoded_pages,yellow_exact=y.exact_pages,yellow_planned=y.planned_pages,scalar_dual=sg.dual_pages,scalar_error=sg.dual_error_max,pages=len(m.pages),scalar_bytes=8*len(geo._bounds),yellow_bytes=sum(q.nbytes() for q in p if q is not None),seal_ms=ts,scalar_compile_ms=tg,yellow_compile_ms=tp,exact=True))
                    print(seed,n,dense,width,flush=True)
    return dict(scope='Wave15B independent current scalar comparator; exact stock results, no new model or native claim',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
