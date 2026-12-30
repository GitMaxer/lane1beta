"""Bounded one-thread comparison; synthetic typed atlas, no native owner."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from . import AtlasRouter, Profile
from .qualified_cache import QualifiedAtlasRouter,EpochQualifiedAtlasRouter
from .schema import AXES


def run(n, repeats=12, seed=4619, router_type=QualifiedAtlasRouter):
    from ..global_merge.smoke import BASE,SHARED
    import sys
    sys.path.extend(map(str,(*SHARED,BASE.parent/'hmce'/'typed_atlas',BASE.parent/'hmce'/'ukc_bridge')))
    from knowledge_core import KnowledgeCore
    from test_knowledge_core import cue, row
    from typed_atlas import Atlas,Limits,Category,CategorySpec,IdentityWitness,Owner,Parameter,ParameterSpec,Source,Span
    from typed_view import TypedKnowledgeView
    rng=np.random.default_rng(seed)
    core=KnowledgeCore(); owner=Owner('cache-benchmark')
    atlas=Atlas(owner,limits=Limits(evidence_per_source=80),categories=tuple(CategorySpec(a) for a in AXES),
                parameters=(ParameterSpec('confidence','float64','1',0.,1.),))
    bridge=TypedKnowledgeView(core,atlas,owner)
    core.add_anchor('term',rng.normal(size=64)); examples=[]
    for i in range(n):
        target=f'sense{i}'; v=f'cue{i}'
        core.add_anchor(target,rng.normal(size=64)); core.add_anchor(v,rng.normal(size=64))
        row(core,'s',f'row{i}',('term',v,target)); examples.append((cue(core,'s','attribute',v),))
        a=atlas.mint(owner,target); raw=b'x c p'; span=Span(2,3,b'c')
        observations=tuple(Category(a,axis,label,bool((i+j)%2),span) for axis,labels in AXES.items() for j,label in enumerate(labels))
        observations+=(Parameter(a,'confidence','1',1.,1.,Span(4,5,b'p')),)
        pin=atlas.register(owner,Source(target,0,target,raw,(IdentityWitness(a,Span(0,1,b'x')),),observations))
        bridge.bind(target,a,pin)
    cold=AtlasRouter(bridge,'s','object',tuple(examples)); fast=router_type(bridge,'s','object',tuple(examples));
    queries=[rng.normal(size=64) for _ in range(repeats)]
    assert cold.classify(queries[0])==fast.classify(queries[0]);
    timings=[[],[]]; same=0
    for i,x in enumerate(queries):
        outputs=[None,None]
        for k in (i%2,1-i%2):
            router=(cold,fast)[k]; t=perf_counter(); outputs[k]=router.classify(x); timings[k].append(perf_counter()-t)
        assert outputs[0]==outputs[1]; same+=1
    return {'rows':n,'labels':64,'exact':same,'total':repeats,'fit_rebuilds':fast.fit_rebuilds,
            'fresh_median_ms':median(timings[0])*1000,'warm_median_ms':median(timings[1])*1000,
            'speedup':median(timings[0])/median(timings[1])}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    result={'scope':'synthetic current typed views, exact classifier output comparison, no native claim',
            'full_fresh_validation':[run(n) for n in (4,16,32)],'epoch_fast':[run(n,router_type=EpochQualifiedAtlasRouter) for n in (4,16,32)]}
    a.out.write_text(json.dumps(result,indent=2)+'\n'); print(result)
