"""Mechanics independent of owner. Actual pinned native prep method, stub tick."""
import ast,hashlib,math,types,unittest
from pathlib import Path
import torch
from torch.nn import functional as F
from trajectory import vectors,training_trajectory
M=types.SimpleNamespace
def native_method():
    path=Path(__file__).resolve().parents[3]/"ziwago/organism/flat.py"
    if not path.exists():
        import os
        path=Path(os.environ["P52_NATIVE_FLAT"])
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!="65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30":raise RuntimeError("unreviewed native method source")
    tree=ast.parse(raw.decode())
    fn=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=="_prepare_language_sequence")
    for a in fn.args.args+fn.args.kwonlyargs:a.annotation=None
    fn.returns=None
    ns={"F":F,"torch":torch}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),ns)
    return ns[fn.name]
class Fake:
    _prepare_language_sequence=native_method()
    def __init__(self):
        self.chemistry=M(tick=0);self.inputs=[];self.moe_cortex=M(capture_query_integration=False)
    def _require_life(self):return M(hippo=None)
    def _single_tick_cortical_step(self,x,**kw):
        self.chemistry.tick+=1;self.inputs.append(x.clone())
        return M(active_expert_names=[str(self.chemistry.tick)])
class Trajectory(unittest.TestCase):
    def setup(self):
        q=torch.zeros(64);q[0]=1;r=torch.zeros(64);r[2]=1;core=Fake()
        p=M(context_residual64=r);d=M(authority=True,receipt=object(),vector=q);e=M(source_id="observed");receipt=object()
        writer=M(current_event=e,current_receipt=receipt)
        scope=M(resolve_selected=lambda c,x:p,validate_current=lambda c,x:x is p)
        query=M(lease=object(),selected=d,source_scope=scope,event=e,receipt=receipt,proposals=[(d,p)])
        return q,r,core,p,writer,query
    def test_equal_norm_angle(self):
        q,r,*_=self.setup();a=vectors(q,r,"context");b=vectors(q,r,"sham")
        self.assertAlmostEqual(float(a@q),math.cos(.65),places=6);self.assertAlmostEqual(float(b@q),float(a@q),places=6)
        self.assertAlmostEqual(float(a.norm()),1.,places=6);self.assertFalse(torch.equal(a,b));self.assertIs(vectors(q,r,"repeat"),q)
    def test_actual_native_method_order_budget(self):
        for mode in ("repeat","context","sham"):
            q,r,c,p,w,query=self.setup();ledger=[]
            with training_trajectory(c,w,query,mode,ledger):
                c._prepare_language_sequence(q,[q],fast=True,hippocampal_learning_override=True)
            self.assertEqual(c.chemistry.tick,4);self.assertEqual(len(ledger),1);self.assertTrue(ledger[0]["authorized"])
            self.assertTrue(torch.equal(c.inputs[0],q) and torch.equal(c.inputs[2],q) and torch.equal(c.inputs[3],torch.roll(q,1)))
            self.assertTrue(torch.equal(c.inputs[1],vectors(q,r,mode)))
            self.assertNotIn("_prepare_language_sequence",vars(c))
    def test_unauthorized_no_context(self):
        q,r,c,p,w,query=self.setup();ledger=[];w.current_receipt=object()
        with training_trajectory(c,w,query,"context",ledger):c._prepare_language_sequence(q,[q],fast=True,hippocampal_learning_override=True)
        self.assertFalse(ledger[0]["authorized"]);self.assertTrue(all(torch.equal(i,q)for i in c.inputs[:3]))
    def test_inference_refusal_and_restore(self):
        q,r,c,p,w,query=self.setup()
        with self.assertRaises(RuntimeError):
            with training_trajectory(c,w,query,"context",[]):c._prepare_language_sequence(q,[q],fast=True)
        self.assertEqual(c.chemistry.tick,0);self.assertNotIn("_prepare_language_sequence",vars(c))
    def test_mid_sequence_revocation_fails(self):
        q,r,c,p,w,query=self.setup();query.source_scope.validate_current=lambda c,x:c.chemistry.tick==0
        with self.assertRaises(RuntimeError):
            with training_trajectory(c,w,query,"context",[]):c._prepare_language_sequence(q,[q],fast=True,hippocampal_learning_override=True)
        self.assertEqual(c.chemistry.tick,1);self.assertNotIn("_single_tick_cortical_step",vars(c));self.assertNotIn("_prepare_language_sequence",vars(c))
if __name__=="__main__":unittest.main()
