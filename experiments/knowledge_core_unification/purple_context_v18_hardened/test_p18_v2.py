"""P18 v2 isolated native-source component contracts (no Flat owner/training)."""
import ast,contextlib,copy,hashlib,unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from ziwago.cortex.afferent_delivery import recovery_window
from ziwago.cortex.moe_cortex import ZoneEventFrame,MeshChemicalSnapshot
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
import ziwago.cortex.moe_cortex as _moe
from probe_v2 import (SUBSET,DECLARED,FRAME_FIELDS,PROVENANCE,observe,
    positive_first_only,frame_receipt,source_event,assert_native_source,declared_payload)
from audit_v2 import check_call,comparison

ROOT=Path(_moe.__file__).resolve().parents[1]
src=ROOT/"organism/flat.py"
assert hashlib.sha256(src.read_bytes()).hexdigest()==PROVENANCE["native_flat_sha256"]
node=next(n for n in ast.walk(ast.parse(src.read_text())) if isinstance(n,ast.FunctionDef)
          and n.name=="_present_language_window")
env=dict(torch=torch,copy=copy,recovery_window=recovery_window)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),"exec"),env)
NATIVE=env[node.name]

@contextlib.contextmanager
def hook(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name)
    setattr(obj,name,fn)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)

def kw(**changes):
    return dict(concepts=["fixture"],cortical_learning=False,hippocampal_learning=False,
                dwell_value_signal=.2,min_dwell=2,extra_windows=1)|changes

def make_frame(tick,kind="event",chemical=.2):
    # Actual native frozen dataclass and optional source-mask semantics, with
    # constructive tiny CPU payloads, not measured Flat physiology.
    m=None if kind=="missing" else torch.tensor([[0 if kind=="event" else -1,-1]])
    chem=MeshChemicalSnapshot(tick,"awake",{"da_phasic":chemical},
        torch.tensor([[.8,.1,.0]],dtype=torch.float32))
    return ZoneEventFrame(tick,(0,),torch.ones(1),torch.ones(1,1,2),chemistry=chem,
            mesh_activity=torch.ones(1,2),mesh_final_source=m,router_input=torch.ones(1,2))

class Fixture:
    def __init__(self,kinds=("event",),full=True,chemical=.2):
        self.chemistry=NS(tick=0,phase="awake");self.kinds=kinds;self.calls=[];self.chemical=chemical
        self.life=NS(cfg=NS(language_full_window=full,ticks_per_token=4),present=self.present)
        self.spiking_language_loop=NS(stop_on_zonal_event=True,
            _final_zonal_source_mask=SpikingLanguageLoop._final_zonal_source_mask)
    def _require_life(self):return self.life
    def _present_language_window(self,x,**kwargs):return NATIVE(self,x,**kwargs)
    def present(self,owner,x,**options):
        assert owner is self
        kind=self.kinds[min(len(self.calls),len(self.kinds)-1)]
        self.calls.append(options)
        frames=[]
        for _ in range(4):
            self.chemistry.tick+=1;frames.append(make_frame(self.chemistry.tick,kind,self.chemical))
        return NS(zone_event_frames=tuple(frames),spike_count_window=torch.zeros(4,1),
                  dwell_telemetry={"actual_ticks":4})

def call(mode="stock",scope=SUBSET,kinds=("event",),chemical=.2,tokens=2):
    c=Fixture(kinds,chemical=chemical)
    with observe(c,mode,hook,scope=scope)as(groups,physical):
        for i in range(tokens):c._present_language_window(None,**kw(extra_windows=0 if mode=="stock" else 1))
    decisions=[10,50256][:tokens];reads=[]
    for i,g in enumerate(groups):
        rr=[f for w in g for f in w["frames"]]
        reads.append(dict(prefix=decisions[:i],frames=rr,vocab=50257,
            read=data_sha256(("read",i)),logits=data_sha256(("scores",i)),
            capture={k:data_sha256((k,i))for k in ("encoded","mixed","before")}))
    return dict(key="same",before="owner",after="post",mode=mode,decisions=decisions,
        groups=groups,reads=reads,outside=[],ticks=len(physical),extra=sum(len(g)-1 for g in groups),
        extra_ticks=sum(w["ticks"]for g in groups for w in g[1:]),
        first=True,eventful=True,eos=tokens==2,exact=tokens==2)

class Tests(unittest.TestCase):
    def test_exact_pinned_source(self):
        assert_native_source()
    def test_actual_native_first_window_policy(self):
        for full in (False,True):
            a=Fixture(full=full);b=Fixture(full=full)
            x=NATIVE(a,None,**kw());y=positive_first_only(b,None,**kw())
            self.assertEqual(a.calls,b.calls);self.assertEqual(x.dwell_telemetry,y.dwell_telemetry)
            self.assertEqual(a.chemistry.tick,b.chemistry.tick)
            self.assertEqual([frame_receipt(f,DECLARED) for f in x.zone_event_frames],
                             [frame_receipt(f,DECLARED) for f in y.zone_event_frames])
    def test_actual_optional_mask_none_native_compatible(self):
        a,b=Fixture(("missing",)),Fixture(("missing",))
        x=NATIVE(a,None,**kw());y=positive_first_only(b,None,**kw())
        self.assertEqual(a.calls,b.calls);self.assertEqual(x.dwell_telemetry,y.dwell_telemetry)
        self.assertEqual(a.chemistry.tick,b.chemistry.tick);self.assertEqual(a.chemistry.tick,4)
        self.assertEqual(source_event(b,y.zone_event_frames),dict(event=False,mesh_frames=4,source_masks=0))
        c=call("cap1",kinds=("missing",),tokens=1)
        self.assertEqual(c["extra"],0);self.assertEqual(check_call(c),SUBSET)
        comp=comparison(c,c)
        self.assertEqual((comp["missing_source_masks"],comp["eventless_source_observed"]),(1,0))
    def test_actual_native_recovery_and_scope(self):
        x=call("cap1",kinds=("silent","event"),tokens=1)
        self.assertEqual((x["extra"],x["ticks"],x["extra_ticks"]),(1,8,4))
        self.assertEqual(x["groups"][0][0]["source_masks"],4)
        self.assertFalse(x["groups"][0][0]["event"])
        self.assertTrue(x["groups"][0][1]["event"])
        self.assertEqual(check_call(x),SUBSET)
    def test_both_frozen_before_native_tick(self):
        for cval,hval in ((True,False),(False,True),(None,False),(False,None),(0,False),(False,0)):
            c=Fixture()
            with self.assertRaises(ValueError):
                positive_first_only(c,None,**kw(cortical_learning=cval,hippocampal_learning=hval))
            self.assertEqual(c.chemistry.tick,0);self.assertFalse(c.calls)
            old=c.life.present
            with self.assertRaises(ValueError):
                with observe(c,"cap1",hook):
                    c._present_language_window(None,**kw(cortical_learning=cval,hippocampal_learning=hval))
            self.assertEqual(c.chemistry.tick,0);self.assertEqual(c.life.present,old)
    def test_real_native_dataclass_all_fields_vs_subset(self):
        f=make_frame(1);g=replace(f,chemistry=replace(f.chemistry,global_state={"da_phasic":.8}))
        h=replace(f,mesh_final_source=torch.tensor([[-2,-1]]))
        self.assertEqual(len(declared_payload(f)),len(FRAME_FIELDS))
        self.assertEqual(frame_receipt(f,SUBSET),frame_receipt(g,SUBSET))
        self.assertEqual(frame_receipt(f,SUBSET),frame_receipt(h,SUBSET))
        self.assertNotEqual(frame_receipt(f,DECLARED)[1],frame_receipt(g,DECLARED)[1])
        self.assertNotEqual(frame_receipt(f,DECLARED)[1],frame_receipt(h,DECLARED)[1])
        self.assertIsNone(frame_receipt(f,SUBSET)[1])
    def test_scope_mismatch_and_declared_history(self):
        a=call(scope=DECLARED,chemical=.2);b=call(scope=DECLARED,chemical=.8)
        r=comparison(a,b)
        self.assertEqual((r["eligible"],r["subset_frame_equal"],r["declared_frame_equal"]),(1,1,0))
        self.assertEqual(r["stop"],"different_physical_or_read_history")
        s=call(scope=SUBSET);r=comparison(s,s)
        self.assertEqual(r["eligible"],2);self.assertIsNone(r["declared_frame_equal"])
        self.assertEqual(comparison(s,a)["stop"],"incompatible_frame_evidence_scope")
    def test_observed_input_divergence_breaks_current_and_future(self):
        a=call();b=copy.deepcopy(a)
        for k in ("encoded","mixed","before"):
            b=copy.deepcopy(a);b["reads"][0]["capture"][k]=data_sha256(("different",k))
            r=comparison(a,b)
            self.assertEqual((r["eligible"],r["input_divergent"]),(0,1))
            self.assertEqual(r["stop"],"different_observed_input")
        b=copy.deepcopy(a);b["reads"][1]["capture"]["before"]=data_sha256("later")
        self.assertEqual(comparison(a,b)["eligible"],1)
    def test_physical_read_join_and_tick_uniqueness(self):
        a=call();b=copy.deepcopy(a)
        b["reads"][0]["frames"][0]=(1,data_sha256("forged"),*b["reads"][0]["frames"][0][2:])
        with self.assertRaises(ValueError):check_call(b)
        b=copy.deepcopy(a);b["outside"]=[b["reads"][0]["frames"][0]];b["ticks"]+=1
        with self.assertRaises(ValueError):check_call(b)
    def test_reordered_token_windows_rejected(self):
        a=call()
        a["groups"][0][0]["frames"],a["groups"][1][0]["frames"]=a["groups"][1][0]["frames"],a["groups"][0][0]["frames"]
        for g,r in zip(a["groups"],a["reads"]):r["frames"]=[f for w in g for f in w["frames"]]
        with self.assertRaises(ValueError):check_call(a)
    def test_missing_source_masks_not_recovery_evidence(self):
        a=call("cap1",kinds=("silent","event"),tokens=1)
        a["groups"][0][0]["source_masks"]=0
        with self.assertRaises(ValueError):check_call(a)
    def test_scope_label_integrity(self):
        a=call();a["groups"][0][0]["declared_frames"]=[data_sha256("fake")]*4
        with self.assertRaises(ValueError):check_call(a)
        a=call(scope=DECLARED);a["groups"][0][0]["declared_frames"].pop()
        with self.assertRaises(ValueError):check_call(a)
    def test_subclasses_or_unexpected_frame_fields_not_full_receipts(self):
        f=make_frame(1);object.__setattr__(f,"unexpected",1)
        with self.assertRaises(ValueError):frame_receipt(f,DECLARED)
    def test_observer_stale_hook_budget(self):
        c=Fixture();old=c._present_language_window
        with self.assertRaises(ValueError):
            with observe(c,"stock",hook):
                for _ in range(3):c._present_language_window(None,**kw(extra_windows=0))
        self.assertEqual(c.chemistry.tick,8)
        self.assertEqual(c._present_language_window,old)

if __name__=="__main__":unittest.main()
