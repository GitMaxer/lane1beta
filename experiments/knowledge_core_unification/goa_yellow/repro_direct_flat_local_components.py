"""Public actual same-hash malformed component counterexamples."""
import argparse,json
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .cognitive_menu import dispatch
from .test_direct_flat_local_components import fixture,public_arms

def run(core):
    c=load_core(core);b=bind_hkb_read(c.read)
    for kind in ('source','object','role'):
        for multiple in (False,True):
            w,laws,affected,_=fixture(c,kind,multiple);plain=c.Map.load(w.dump())
            for label,x in (('malformed_subtype',w),('canonical_dump_reload',plain)):
                for i in public_arms(b,x,laws,affected):
                    r=dispatch(x,i,budget=100000,hkb_binding=b);z=r.result
                    answer=getattr(z,'answer',None);proof=getattr(z,'result',None)
                    print(json.dumps(dict(kind=kind,law_count=len(laws),case=label,version=x.version,scope_version=x.scope_versions['ctx'],
                        intent=type(i).__name__,mode=getattr(i,'mode',None),status=r.status,reason=r.reason,charged=r.charged,
                        values=getattr(z,'values',None),primary_qualified=getattr(z,'primary_qualified',None),
                        answer_status=getattr(answer,'status',None),answer_values=getattr(answer,'values',None),
                        actual_observations=tuple((e.id,e.object,e.source) for e in getattr(z,'observations',())),
                        path_witnesses=tuple((v.object,tuple((rec.id,rec.source) for hop in v.hops+v.guards for rec in hop.receipts)) for v in getattr(proof,'witnesses',()))),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);run(p.parse_args().hkb_core)
