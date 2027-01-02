"""Lawless strict_path opt-in facade closure and legacy alias parity."""
import os,sys,subprocess,pickle,unittest
from dataclasses import replace
from pathlib import Path
from . import fast_menu as fast
from .test_fast_menu import load_actual,equal_calls
from .proofs import Query
from .hkb_direct import bind_hkb_read
class StrictFastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.actual=load_actual()
    def test_inprocess_public_aliases_and_pickle(self):
        from . import adaptive_routing,pipeline,pipeline_pooled,path_read
        from .routing_mode import Mode
        from .pooled_stage_core import Stage,pooled_stage,_limit,_pooled
        self.assertIs(adaptive_routing.Mode,Mode);self.assertIs(pipeline.Stage,Stage);self.assertIs(pipeline_pooled.Stage,Stage)
        self.assertIs(pipeline_pooled.pooled_stage,pooled_stage);self.assertIs(path_read.pooled_stage,pooled_stage)
        self.assertIs(pipeline._limit,_limit);self.assertIs(pipeline_pooled._limit,_limit);self.assertIs(pipeline_pooled._pooled,_pooled)
        for obj,old in ((Mode,adaptive_routing),(Stage,pipeline),(pooled_stage,pipeline_pooled),(_pooled,pipeline_pooled),(_limit,pipeline)):
            self.assertEqual(obj.__module__,old.__name__);self.assertIs(pickle.loads(pickle.dumps(obj)),obj)
            self.assertIs(pickle.loads(('c'+old.__name__+'\n'+obj.__name__+'\n.').encode()),obj)
        self.assertIs(pickle.loads(pickle.dumps(Mode.FAST)),Mode.FAST)
    def test_actual_lawless_full_parity(self):
        h,w,l,b,_=self.actual
        changed=w.revise(add=[replace(w.records['B3'],key='bad',obj='медь')])
        for ww,scope,q in ((w,'Б',Query('конь',l[0].head)),(w,'А',Query('конь',l[0].head)),(changed,'Б',Query('конь',l[0].head)),(w,'missing',Query('конь',l[0].head)),(w,'Б',Query('конь',l[0].head,'медь'))):
            for audit in (False,True):
                i=fast.RelationIntent('owner',ww.version,scope,q,(),audit)
                for cap in (0,1,16,64,90,92,1024):
                    for resources in (None,fast.ResourceHint('owner',ww.version,128,64)):
                        equal_calls(ww,i,budget=cap,resources=resources,hkb_binding=b)
                for binding in (b,None,replace(b),object()):equal_calls(ww,i,budget=1024,hkb_binding=binding)
                equal_calls(ww,i,budget=1024,hkb_binding=b,navigation=object())
                equal_calls(ww,replace(i,generation='stale'),budget=1024,hkb_binding=b)
    def test_fresh_no_learner_or_full_menu_load(self):
        h,w,l,b,ref=self.actual;root=str(Path(__file__).resolve().parents[1]);pkg=__package__
        script=f'''import sys,json
sys.path.insert(0,{root!r});sys.path.insert(0,{str(ref)!r})
import hkb
from pathlib import Path
from {pkg}.fast_menu import dispatch,RelationIntent,ResourceHint,Query
bundle=json.loads((Path({str(ref)!r})/'examples/chess.json').read_text());w=hkb.Map.load(bundle['map']);laws=tuple(hkb.Law.load(x) for x in bundle['laws'])
i=RelationIntent('owner',w.version,'Б',Query('конь',laws[0].head),(),audit_laws=True)
r=dispatch(w,i,budget=1024,resources=ResourceHint('owner',w.version,128,0));assert r.status=='fact'
allowed={{'{pkg}','{pkg}.fast_menu','{pkg}.cognitive_types','{pkg}.resource_math','{pkg}.proofs','{pkg}.extraction','{pkg}.hkb_direct','{pkg}.law_catalog','{pkg}.fact_dispatch','{pkg}.qualified_fact_read','{pkg}.path_read','{pkg}.pooled_stage_core','{pkg}.routing_mode','{pkg}.path_extraction','{pkg}.path_plan_verify','{pkg}.linear_path_extraction'}}
loaded={{x for x in sys.modules if x.startswith('{pkg}')}};assert loaded<=allowed,loaded-allowed
i=RelationIntent('owner',w.version,'Б',Query('конь',laws[0].head),laws,mode='strict_path')
dispatch(w,i,budget=1024);assert '{pkg}.cognitive_menu' in sys.modules
'''
        subprocess.run([sys.executable,'-c',script],check=True,capture_output=True,text=True)
if __name__=='__main__':unittest.main()
