import math,unittest
from unittest.mock import patch
import numpy as np
import torch
import source_panel as s
import post_cleanup_adapter as p
from native_adapter import make_atlas,array_receipt
class FakeReadout:
    def __init__(self):
        self.w_ca3_attractors=torch.nn.functional.normalize(torch.arange(1,65,dtype=torch.float32),dim=0).reshape(1,-1)
        self.last_top_pole_idx=0;self.last_top_pole_resonance=.8;self.last_ca3_no_match=False
        self.raw=None
    def clean_up_stimulus_in_ca3_attractor(self,q,*a,**kw):
        self.raw=q.detach().clone()
        return self.w_ca3_attractors[0],[(.8,self.w_ca3_attractors[0])]
class Owner:
    def __init__(self):
        self.dendritic_plateau_readout=FakeReadout();self.last_selected_ca3_pole_indices=[0];self.last_selected_ca3_pole_resonances=[.8]
        self.chemistry=type("Clock",(),{"tick":0})();self.raw=torch.linspace(-1,1,64);self.actual=None;self.poles=None
    def compute_clause_attractor_poles(self,prompt,*a,**kw):
        q,info=self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(self.raw)
        return [q]
    def _prepare_language_query(self,prompt,q_raw,*a,**kw):
        poles=self.compute_clause_attractor_poles(prompt);self.actual=poles[0].detach().clone();self.poles=poles
        return poles[0],poles,None
class PostScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atlas,_=make_atlas("A")
        cls.source=s.sources("A")[0];cls.neg=s.negatives()[0]
    def test_receipt_post_stock_route(self):
        for mode in ("post_adaptive","post_sham"):
            core=Owner();logs=[];orig=core.dendritic_plateau_readout.w_ca3_attractors.clone();source=self.source
            with patch.object(p,"bpe_witness",return_value=([10],[])):
                with p.NativeScope(core,self.atlas,mode,[source],logs.append).scope()as sense:
                    q,poles,_=core._prepare_language_query(source.prompt,core.raw,query_preparation_mode="native")
                    self.assertEqual(sense.calls,1)
            self.assertTrue(torch.equal(core.raw,core.dendritic_plateau_readout.raw))
            self.assertTrue(torch.equal(orig,core.dendritic_plateau_readout.w_ca3_attractors))
            self.assertTrue(torch.equal(core.actual,q));self.assertTrue(torch.equal(poles[0],q))
            self.assertEqual(core.last_selected_ca3_pole_indices,[0])
            self.assertFalse(torch.equal(q,orig[0]))
            g=logs[-1]["post_transport"]
            self.assertEqual(g["actual"]["sha256"],array_receipt(q.numpy())["sha256"])
            self.assertEqual(g["base"]["sha256"],array_receipt(orig[0].numpy())["sha256"])
            self.assertLess(abs(g["control"]["actual_angle"]-.35),2e-6)
            self.assertNotIn("_prepare_language_query",vars(core));self.assertNotIn("compute_clause_attractor_poles",vars(core));self.assertNotIn("clean_up_stimulus_in_ca3_attractor",vars(core.dendritic_plateau_readout))
    def test_negative_passthrough(self):
        core=Owner();logs=[]
        with patch.object(p,"bpe_witness",return_value=([10],[])):
            with p.NativeScope(core,self.atlas,"post_adaptive",[self.neg],logs.append).scope():
                q,_,_=core._prepare_language_query(self.neg.prompt,core.raw)
        self.assertTrue(torch.equal(q,core.dendritic_plateau_readout.w_ca3_attractors[0]))
        self.assertIsNone(logs[-1]["post_transport"]);self.assertIsNone(logs[0]["geometry"])
    def test_actual_row_not_overwritten(self):
        core=Owner();mode="post_adaptive"
        core.last_selected_ca3_pole_indices=[1]
        with patch.object(p,"bpe_witness",return_value=([10],[])):
            with self.assertRaises((RuntimeError,IndexError)):
                with p.NativeScope(core,self.atlas,mode,[self.source],lambda _:None).scope():core._prepare_language_query(self.source.prompt,core.raw)
        self.assertNotIn("_prepare_language_query",vars(core));self.assertNotIn("compute_clause_attractor_poles",vars(core))
    def test_angle_norm_and_orthogonal_sham(self):
        vals=[];base=None
        for mode in ("post_adaptive","post_sham"):
            core=Owner();base=core.dendritic_plateau_readout.w_ca3_attractors[0].numpy().astype(np.float64);logs=[]
            with patch.object(p,"bpe_witness",return_value=([10],[])):
                with p.NativeScope(core,self.atlas,mode,[self.source],logs.append).scope():
                    q,_,_=core._prepare_language_query(self.source.prompt,core.raw);vals.append(q.numpy().astype(np.float64))
        base=base/np.linalg.norm(base)
        x,y=[z/np.linalg.norm(z)-math.cos(.35)*base for z in vals]
        self.assertLess(abs(float((x/np.linalg.norm(x))@(y/np.linalg.norm(y)))),2e-6)
    def test_uniform_independent_of_source_when_stock_pole_equal(self):
        x,y=s.sources("A")[0],s.sources("A")[4]
        results={}
        for mode in("post_adaptive","post_sham","post_uniform"):
            vals=[]
            for source in(x,y):
                core=Owner();logs=[]
                with patch.object(p,"bpe_witness",return_value=([10],[])):
                    with p.NativeScope(core,self.atlas,mode,[source],logs.append).scope():
                        q,_,_=core._prepare_language_query(source.prompt,core.raw);vals.append(q.numpy())
                self.assertLess(abs(logs[-1]["post_transport"]["control"]["actual_angle"]-.35),2e-6)
            results[mode]=vals
        self.assertTrue(np.array_equal(*results["post_uniform"]))
        self.assertFalse(np.array_equal(*results["post_adaptive"]))
        self.assertFalse(np.array_equal(*results["post_sham"]))
if __name__=="__main__":unittest.main(verbosity=2)
