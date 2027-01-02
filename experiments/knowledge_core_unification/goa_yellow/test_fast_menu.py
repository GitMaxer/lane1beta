"""Public exact aliases and opt-in cold explicit dispatch parity."""
import os,sys,json,subprocess,pickle
from pathlib import Path
from dataclasses import replace
import unittest
from . import cognitive_menu as full,fast_menu as fast
from .hkb_direct import bind_hkb_read,direct_hkb_read,DirectBudget
from .law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
from .fact_dispatch import FactOnlyQuery
from .proofs import Query
from .extraction import GraphRequest
from .resource_math import resource_cap
from .adaptive_routing import resource_cap as routing_resource_cap

def load_actual():
    ref=Path(os.environ.get('GOA_U16_REFERENCE','/workspace/shared/goa_native/u16_transfer_reference'))
    if not ref.is_dir():raise unittest.SkipTest('authorised actual U16 fixture unavailable')
    sys.path.insert(0,str(ref))
    import hkb
    b=binding=bind_hkb_read(hkb.read);bundle=json.loads((ref/'examples/chess.json').read_text())
    w=hkb.Map.load(bundle['map']);laws=tuple(hkb.Law.load(x) for x in bundle['laws'])
    return hkb,w,laws,b,ref

def check_type_identity_and_legacy_pickle_aliases():
    for name in ('ResourceHint','RelationIntent','ObservationIntent','GraphWork','CognitiveResult'):
        a=getattr(fast,name);assert a is getattr(full,name) and a.__module__==full.__name__
        old=('c'+full.__name__+'\n'+name+'\n.').encode()
        assert pickle.loads(old) is a
    assert routing_resource_cap is resource_cap

def equal_calls(w,i,**kw):
    try:a=full.dispatch(w,i,**kw)
    except Exception as e:
        try:fast.dispatch(w,i,**kw)
        except Exception as other:assert type(other) is type(e) and str(other)==str(e);return None
        raise AssertionError('fast failed to raise same exception')
    b=fast.dispatch(w,i,**kw);assert a==b and type(a) is type(b)
    assert a.charged==b.charged<=kw['budget'] and not a.execution_permitted and not b.execution_permitted
    return a

def check_visible_actual_and_refusals(actual):
    h,w,laws,b,ref=actual
    for scope in ('А','Б','В','Г'):
        i=fast.RelationIntent('owner',w.version,scope,Query('конь',laws[0].head),laws,mode='hkb_visible')
        for cap in (0,1,16,64,256,1024,100000):
            for resources in (None,fast.ResourceHint('owner',w.version,256,0),fast.ResourceHint('owner',w.version,128,64)):
                r=equal_calls(w,i,budget=cap,hkb_binding=b,resources=resources)
                if r.result is not None:
                    d=direct_hkb_read(b,w,laws,scope,'конь',DirectBudget(max_visible_units=r.effective_budget),owner='owner',generation=w.version,expected_scope_version=w.scope_versions.get(scope,''))
                    assert d==r.result and r.charged==d.cost.visible_units
        for binding in (None,replace(b),object()):equal_calls(w,i,budget=100000,hkb_binding=binding)
        for resources in (object(),fast.ResourceHint('foreign',w.version,256,0),fast.ResourceHint('owner','stale',256,0),fast.ResourceHint('owner',w.version,257,0),fast.ResourceHint('owner',w.version,True,0)):
            equal_calls(w,i,budget=100000,hkb_binding=b,resources=resources)
        equal_calls(w,replace(i,generation='stale'),budget=100000,hkb_binding=b)
        equal_calls(w,replace(i,query=Query('конь','замена')),budget=100000,hkb_binding=b)
        equal_calls(w,i,budget=100000,hkb_binding=b,navigation=object())
        for options in (dict(budget=-1),dict(budget=True),dict(budget=100,audit_mode='bad'),dict(budget=100,build_mode='bad')):
            equal_calls(w,i,hkb_binding=b,**options)

def check_observation_actual_and_raw(actual):
    h,w,laws,b,_=actual
    conflict=w.revise(add=[replace(w.records['B3'],key='bad',obj='медь')]) # exact upstream ScopeTests revision
    for world,scope,subject,role in ((w,'А','конь','материал_фигуры'),(w,'Б','конь','материал_фигуры'),(conflict,'Б','конь','материал_фигуры')):
        pin,_=caller_catalog_pin(b,world,laws,owner='owner',context=scope)
        cat=issue_law_catalog(b,world,laws,pin,CatalogBudget(max_work_units=100000)).catalog
        assert cat is not None
        for raw in (False,True):
            i=fast.ObservationIntent(pin,cat,FactOnlyQuery(subject,role,'observed_fact_only'),raw,laws if raw else None)
            for cap in (0,1,16,64,256,1024,100000):
                for binding in (b,None,replace(b)):
                    equal_calls(world,i,budget=cap,hkb_binding=binding)
            equal_calls(world,i,budget=100000,hkb_binding=b,navigation=object())
            equal_calls(world,i,budget=100000,hkb_binding=b,resources=fast.ResourceHint('foreign',world.version,256,0))
            changed=world.revise(retract=[world.facts[0].key]);equal_calls(changed,i,budget=100000,hkb_binding=b)

def check_lazy_fallback_same_public_semantics(actual):
    h,w,laws,b,_=actual
    i=fast.RelationIntent('owner',w.version,'Б',Query('конь',laws[0].head),laws,mode='strict_path')
    for cap in (0,64,100000):equal_calls(w,i,budget=cap,hkb_binding=b)
    q=GraphRequest('owner',w.version,'Б',tuple(r.name for r in w.roles),subjects=('конь','пуговица'),expected_scope_version=w.scope_versions['Б'])
    i=full.GraphIntent(q)
    for cap in (0,64,100000):equal_calls(w,i,budget=cap,hkb_binding=b)

def check_fresh_process_fast_closure(actual):
    h,w,laws,b,ref=actual
    root=str(Path(__file__).resolve().parents[1]);pkg=__package__
    script=f'''import sys,json
sys.path.insert(0,{root!r});sys.path.insert(0,{str(ref)!r})
import hkb
from pathlib import Path
from {pkg}.fast_menu import dispatch,RelationIntent,ObservationIntent,ResourceHint,Query,FactOnlyQuery
from {pkg}.hkb_direct import bind_hkb_read
from {pkg}.law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
bundle=json.loads((Path({str(ref)!r})/'examples/chess.json').read_text());w=hkb.Map.load(bundle['map']);laws=tuple(hkb.Law.load(x) for x in bundle['laws']);b=bind_hkb_read(hkb.read)
i=RelationIntent('owner',w.version,'Б',Query('конь',laws[0].head),laws,mode='hkb_visible')
r=dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint('owner',w.version,128,0));assert r.result is not None
pin,_=caller_catalog_pin(b,w,laws,owner='owner',context='Б');cat=issue_law_catalog(b,w,laws,pin,CatalogBudget(max_work_units=100000)).catalog
o=ObservationIntent(pin,cat,FactOnlyQuery('конь',laws[0].head,'observed_fact_only'))
r=dispatch(w,o,budget=100000,hkb_binding=b);assert r.result is not None
allowed={{'{pkg}','{pkg}.fast_menu','{pkg}.cognitive_types','{pkg}.resource_math','{pkg}.proofs','{pkg}.extraction','{pkg}.hkb_direct','{pkg}.law_catalog','{pkg}.fact_dispatch','{pkg}.qualified_fact_read'}}
loaded={{x for x in sys.modules if x.startswith('{pkg}')}};assert loaded<=allowed,loaded-allowed
i=RelationIntent('owner',w.version,'Б',Query('конь',laws[0].head),laws,mode='strict_path')
dispatch(w,i,budget=100000,hkb_binding=b);assert '{pkg}.cognitive_menu' in sys.modules
'''
    subprocess.run([sys.executable,'-c',script],check=True,capture_output=True,text=True)

class TestFastMenu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.actual=load_actual()
    def test_identity(self):check_type_identity_and_legacy_pickle_aliases()
    def test_visible(self):check_visible_actual_and_refusals(self.actual)
    def test_observation(self):check_observation_actual_and_raw(self.actual)
    def test_fallback(self):check_lazy_fallback_same_public_semantics(self.actual)
    def test_closure(self):check_fresh_process_fast_closure(self.actual)
if __name__=='__main__':unittest.main()
