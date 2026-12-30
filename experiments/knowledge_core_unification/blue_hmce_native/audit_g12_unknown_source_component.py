"""Wave9 independent G12 component counterexamples (no Flat owner)."""
import types,torch
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from g12_source_panel import inventory,category,key
from g12_precleanup_admission import ScopedGate
from test_g12_admission import FakeGate,Admission
def need(v,m):
 if not v:raise RuntimeError(m)
def begin(g,s,train):
 g.source_event(dict(stage="hmce_begin",source=s.source_id,raw_sha=s.digest,split=s.split,prompt_ids=[1,2,3],train=train))
def end(g,s):g.source_event(dict(stage="hmce_selected",source=s.source_id))
def fallback():
 ss=inventory("A")+inventory("B");train=ss[0];unknown=next(s for s in ss if category(s)=="unknown_ref")
 ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=32,max_pos=4,seed=8551);c=types.SimpleNamespace(dendritic_plateau_readout=ro);logs=[]
 g=ScopedGate(c,ss,"hybrid",logs.append);q=torch.zeros(64);q[0]=1
 with g.scope([train.source_id]):
  begin(g,train,True);end(g,train)
  row=ReadoutBanks._imprint_ca3_pole(ro,q,[1,2],[5],1.);status=ro.register_episode_trace(row,[5])
 need(row==0 and status=="unique","actual source row learned")
 with g.scope():
  begin(g,unknown,False);p,info=ro.clean_up_stimulus_in_ca3_attractor(q);end(g,unknown)
  read=logs[-1];need(read["eligible"]==0 and read["fallback"] and not read["authority"] and read["selected"]==0 and torch.equal(p,ro.w_ca3_attractors[0]),"actual old native fallback")
  rr,res=ro.resolve_episode_pole(q);ctx=dict(pole_idx=rr,resonance=res,trace=ro.episode_trace(rr),trace_status=ro.episode_trace_status(rr))
  cue=Flat._language_apical_cue(c,ctx,0)
  need(rr==0 and res==1 and ctx["trace_status"]=="unique" and torch.equal(cue,ro.w_ca3_attractors[0]),"actual unscoped apical read")
 print("ACTUAL_CONTROL unknown source eligible0/fallback, authority=False, old native selected0, actual global resolve0/resonance1/unique trace, cue exact old row. Controlled equal cue; not natural source proof.")
def sequence():
 s=inventory("A")[0];g=FakeGate(s);logs=[];a=Admission(g,logs.append,True);a.begin();ro=g.ro
 q=g.core.query;pole,info=ro.clean_up_stimulus_in_ca3_attractor(q)
 z=a.decide(g.core,q,pole,info,(s.prompt,),0,s.prompt,(3,1,1),s.prompt,False,{})
 need(z is not None,"membership-only guard accepts reordered/repeated fixture")
 print("ACTUAL_COMPONENT_GUARD admits retained ids 3,1,1 from inputs 1,2,3; not an observed native source failure (pinned original clause filtering preserves order).")
if __name__=="__main__":
 torch.set_num_threads(1);fallback();sequence()
