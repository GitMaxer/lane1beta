"""Cross-process full dataclass/result parity against pre-extraction public menu."""
import sys,os,json,subprocess
from pathlib import Path
from dataclasses import fields,is_dataclass,replace
from collections.abc import Mapping
from enum import Enum
HERE=Path(__file__).parent
BASE=Path(os.environ['GOA_COLD_SNAPSHOT'])
FAST=Path(os.environ['GOA_FAST_SNAPSHOT'])
REF=Path(os.environ['GOA_U16_REFERENCE'])
def canon(x):
    if x is None or type(x) in (str,int,float,bool):return x
    if isinstance(x,Enum):return ('enum',type(x).__module__,type(x).__qualname__,canon(x.value))
    if is_dataclass(x) and not isinstance(x,type):
        return ('dataclass',type(x).__module__,type(x).__qualname__,tuple((f.name,canon(getattr(x,f.name))) for f in fields(x)))
    if isinstance(x,Mapping):return ('mapping',tuple(sorted(((canon(k),canon(v)) for k,v in x.items()),key=lambda z:repr(z[0]))))
    if type(x) in (tuple,list):return (type(x).__name__,tuple(canon(v) for v in x))
    if type(x) in (set,frozenset):return (type(x).__name__,tuple(sorted(map(canon,x),key=repr)))
    raise TypeError('unsupported result field '+type(x).__qualname__)
def child(which):
    snap=BASE if which=='original' else FAST
    sys.path.insert(0,str(snap/'experiments/knowledge_core_unification'));sys.path.insert(0,str(REF))
    import hkb
    if which=='original':from goa_yellow import cognitive_menu as m
    else:from goa_yellow import fast_menu as m
    from goa_yellow.hkb_direct import bind_hkb_read
    from goa_yellow.proofs import Query
    from goa_yellow.fact_dispatch import FactOnlyQuery
    from goa_yellow.law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
    bundle=json.loads((REF/'examples/chess.json').read_text());w=hkb.Map.load(bundle['map']);laws=tuple(hkb.Law.load(x) for x in bundle['laws']);b=bind_hkb_read(hkb.read)
    results=[]
    def record(label,world,intent,**kwargs):
        try:
            r=m.dispatch(world,intent,**kwargs)
            assert not r.execution_permitted and r.charged<=kwargs['budget']
            results.append((label,canon(r),r.charged))
        except (ValueError,TypeError,AttributeError) as e:results.append((label,'exception',type(e).__module__,type(e).__qualname__,str(e)))
    for scope in ('А','Б','В','Г'):
        i=m.RelationIntent('owner',w.version,scope,Query('конь',laws[0].head),laws,mode='hkb_visible')
        for cap in (0,1,16,64,256,1024,100000):
            for tag,hint in (('none',None),('valid',m.ResourceHint('owner',w.version,128,64)),('full',m.ResourceHint('owner',w.version,256,0))):
                record((scope,cap,tag),w,i,budget=cap,hkb_binding=b,resources=hint)
        for tag,binding in (('none',None),('forged',replace(b)),('object',object())):record((scope,'binding',tag),w,i,budget=100000,hkb_binding=binding)
        for tag,hint in (('owner',m.ResourceHint('foreign',w.version,256,0)),('stale',m.ResourceHint('owner','stale',256,0)),('q8',m.ResourceHint('owner',w.version,257,0)),('bool',m.ResourceHint('owner',w.version,True,0)),('object',object())):
            record((scope,'hint',tag),w,i,budget=100000,hkb_binding=b,resources=hint)
        record((scope,'stale'),w,replace(i,generation='stale'),budget=100000,hkb_binding=b)
        record((scope,'law_mismatch'),w,replace(i,query=Query('конь','замена')),budget=100000,hkb_binding=b)
        record((scope,'navigation'),w,i,budget=100000,hkb_binding=b,navigation=object())
        for tag,opts in (('badbudget',dict(budget=-1)),('boolbudget',dict(budget=True)),('badaudit',dict(budget=100,audit_mode='bad')),('badbuild',dict(budget=100,build_mode='bad'))):
            record((scope,tag),w,i,hkb_binding=b,**opts)
    conflict=w.revise(add=[replace(w.records['B3'],key='bad',obj='медь')]) # exact upstream conflict fixture expression
    for tag,world,scope in (('missing',w,'А'),('observed',w,'Б'),('conflict',conflict,'Б')):
        pin,_=caller_catalog_pin(b,world,laws,owner='owner',context=scope)
        cat=issue_law_catalog(b,world,laws,pin,CatalogBudget(max_work_units=100000)).catalog
        for raw in (False,True):
            i=m.ObservationIntent(pin,cat,FactOnlyQuery('конь',laws[0].head,'observed_fact_only'),raw,laws if raw else None)
            for cap in (0,1,16,64,256,1024,100000):
                for binding_tag,binding in (('real',b),('none',None),('forged',replace(b))):
                    record((tag,raw,cap,binding_tag),world,i,budget=cap,hkb_binding=binding)
            record((tag,raw,'nav'),world,i,budget=100000,hkb_binding=b,navigation=object())
            changed=world.revise(retract=[world.facts[0].key]);record((tag,raw,'stale'),changed,i,budget=100000,hkb_binding=b)
    return results
def main():
    script=str(Path(__file__).resolve())
    original=json.loads(subprocess.run([sys.executable,script,'--child','original'],check=True,capture_output=True,text=True).stdout)
    modified=json.loads(subprocess.run([sys.executable,script,'--child','modified'],check=True,capture_output=True,text=True).stdout)
    assert original==modified, next(((a,b) for a,b in zip(original,modified) if a!=b),None)
    Path(os.environ.get('GOA_FAST_RESULT',str(HERE/'FAST_DISPATCH_PARITY.json'))).write_text(json.dumps(original,separators=(',',':'),ensure_ascii=False))
    print('exact full result/exception parity cases',len(original))
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(child(sys.argv[-1]),ensure_ascii=False))
    else:main()
