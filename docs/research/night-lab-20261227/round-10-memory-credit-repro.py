"""Run from candidate repo root with exact baseline integrated.py file as argv[1].
Synthetic same-owner full runtime parity, no private data.
"""
import os,sys,ast,textwrap,json,copy
sys.path.insert(0,os.getcwd());sys.path.insert(0,os.path.join(os.getcwd(),'tests'))
import torch,pytest
from dataclasses import replace
from test_nightlab_10_credit_frame_owner import _dwell
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
import ziwago.organism.integrated as integrated
torch.set_num_threads(1)
src=open(sys.argv[1]).read()
node=next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=='record_credit')
scope=dict(vars(integrated));exec(textwrap.dedent(ast.get_source_segment(src,node)),scope);base_fn=scope['record_credit']
def sha(c):return data_sha256(c.export_runtime_state())
def state(x):return data_sha256(export_runtime_tree(x))
def raw(t):return t.detach().contiguous().view(torch.uint8).numpy().tobytes().hex()
def make_record(c,out,cue,loss,episode):
 anchor=c.export_runtime_state();anchor_sha=data_sha256(anchor)
 def run(base):
  l=c.life;assert sha(c)==anchor_sha
  kw=dict(language_episode=copy.deepcopy(episode),store_hippocampus=episode is not None)
  result=(base_fn(l,c,cue,out,loss,**kw) if base else l.record_credit(c,cue,out,loss,**kw))
  stored=l.hippo.episodic.episodes[-1][5] if result and episode is not None else None
  q=l.replay[-1] if loss is not None else None
  return dict(result=result,post=sha(c),replay_sha=state(l.replay),
    hippocampus_sha=state(l.hippo.episodic),
    queued=None if q is None else dict(cue=raw(q['cue']),priority=q['priority'],
       cols=[{'zone':r['id'],'dtype':str(r['pre'].dtype),'bytes':raw(r['pre'])} for r in q['columns']]),
    stored=None if stored is None else dict(target_ids=stored['target_ids'],
       cortical_traces={str(i):raw(t) for i,t in stored['cortical_traces'].items()}))
 b=run(True)
 c.load_runtime_state(anchor,remove_missing_attributes=True)
 a=run(False)
 return dict(anchor=anchor_sha,output_sha=state(out),exact=b==a,baseline=b,candidate=a)
rows=[]
for amp in [False,True]:
 for loss,ep,legacy,wide in [(0.3,False,False,False),(.3,True,False,False),(None,True,False,False),
                             (.3,False,True,False),(.3,False,False,True)]:
  with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
   c,out,cue=_dwell()
   if legacy:out=replace(out,zone_event_frames=tuple(replace(f,zone_afferents=None) for f in out.zone_event_frames))
   if wide:out=replace(out,zone_event_frames=tuple(replace(f,zone_afferents=f.zone_afferents.double()) for f in out.zone_event_frames))
   episode={'query':torch.ones(64),'target_ids':[3],'key':'actual'} if ep else None
   row=make_record(c,out,cue,loss,episode)
   rows.append(dict(autocast=amp,loss=loss,episode=ep,legacy_absent=legacy,widened=wide,**row))
with pytest.MonkeyPatch.context() as mp:
 c=configure(tiny.__wrapped__(mp),True)
 q=c.compute_stimulus_vec64(c.encode_text('What neurons'));_,_,out,_=c._language_token_distribution(q,[],0,use_tdr=False)
 rows.append(dict(native_language=True,**make_record(c,out,out.presented_input.detach().clone(),.5,None)))
print(json.dumps(rows,sort_keys=True,indent=2))
