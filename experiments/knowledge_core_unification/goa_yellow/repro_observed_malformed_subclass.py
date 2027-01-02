"""Actual upstream same-digest malformed Python subtype counterexamples.

Run only as local diagnostic. Hidden-index case is an owner constructor
integrity limitation; no query-local guard can find unseen malformed rows.
"""
import argparse,json
from dataclasses import asdict
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .cognitive_menu import dispatch,ObservedConjunctiveIntent,ObservedSourceAllocationIntent
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_distinct_sources import DistinctSourceIntent
from .test_observed_exact_hkb_components import exposed_source,exposed_role,path

def run(core):
    c=load_core(core);b=bind_hkb_read(c.read)
    def both(w,i):
        for label,x in (('malformed_subtype',w),('canonical_dump_reload',c.Map.load(w.dump()))):
            r=dispatch(x,i,budget=100000,hkb_binding=b)
            data=dict(case=label,version=x.version,scope_version=x.scope_versions['scope'],status=r.status,reason=r.reason,charged=r.charged)
            for k in ('choices','deficit','patterns','slots'):
                v=getattr(r.result,k,None)
                data[k]=[asdict(z) for z in v] if type(v)is tuple else asdict(v) if v is not None else None
            print(json.dumps(data,ensure_ascii=False))
    w,_=exposed_source(c);p=path(c,w);both(w,ObservedSourceAllocationIntent(DistinctSourceIntent(p,('a','b','d')),'distinct','augment'))
    w,_=exposed_role(c);p=path(c,w);both(w,ObservedConjunctiveIntent(p))
    class Moving(c.Fact):
        def __getattribute__(self,name):
            if name=='subject':return 'b'
            return super().__getattribute__(name)
    w=c.Map({'a':'N','b':'N'},(c.Role('r','N','N'),),(Moving('f','scope','a','r','b','g'),))
    p=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],(PatternVariable('x','N',('a',)),PatternVariable('y','N',('b',))),(PatternAtom('x','r','y'),))
    both(w,ObservedConjunctiveIntent(p))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);run(p.parse_args().hkb_core)
