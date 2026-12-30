"""Owner-free actual donor receipt mutations, not observed native failure."""
import argparse,base64,copy,hashlib,json,sys,types
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3];BASE=HERE.parents[1];RES=BASE/'blue_hmce_research'
sys.path[:0]=[str(RES),str(BASE/'next_native'),str(BASE/'blue_hmce_native'),str(BASE/'blue_hmce_relation_gate'),str(BASE/'blue_hmce_pole_provenance'),str(ROOT)]
import reviewed_draft as old
import reviewed_amended as new
from event_only_admission import EventLedger
from chronology_native_bridge import tensor
def req(v,m):
 if not v:raise RuntimeError(m)
def arr(x):return torch.from_numpy(np.frombuffer(base64.b64decode(x['b64'],validate=True),dtype='<f4').copy())
def capture(path):
 l=EventLedger();fs=[];t=None;h=hashlib.sha256()
 for line in path.open('rb'):
  h.update(line);r=json.loads(line)
  if r['stage']=='event_admission_write'and r['mode']=='full_descriptive':l.rows.setdefault(r['row'],set()).add(r['event_key']);l.exposures.append((r['source'],r['row'],r['observation_sha']))
  if r['stage']=='memory_admission_terminal'and r['mode']=='full_descriptive':t=r
  if r['stage']=='panel'and r['arm']=='full_descriptive'and len(fs)<3:fs.append(r)
 req(h.hexdigest()=='743179a785a232748b9368ccb2df44e452a4f18c2588e2c4f5973f200f86768e' and t['ledger']==l.sha() and len(fs)==3,'exact actual donor typed source ledger/panels')
 packet=json.loads((RES/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());source=next(x for x in packet['rows']if x['source_id']==fs[0]['key'])
 return l,source,fs
def options(poles):
 m=tensor(torch.nn.functional.normalize(torch.roll(arr(poles[-1]),1,dims=-1),p=2,dim=-1))
 return [dict(hippocampal_learning_override=False,actual_q=poles[0],actual_poles=poles,native_derived_motor=m,concepts=['fixture-only'],fast=True)]
def physical_edit(sc,ev,poles,po,order):
 ev=[e for e in ev if not(e['stage']=='physical'and e['prep'])] + [dict(stage='physical',prep=True,input=x,tick=i+1)for i,x in enumerate(poles+[po[0]['native_derived_motor']])]
 pp=next(e for e in ev if e['stage']=='preparation');pp['q']=poles[0];pp['poles']=poles
 prep=next((x for x in sc if x['stage']=='chronology_prepared'),None)
 if prep:prep['input_sha']=[x['sha256']for x in poles+[po[0]['native_derived_motor']]];prep['order']=order
 return ev
def admitted(mod,source,sc,ev,l,mode,po):
 try:
  r=mod.teacher_route_guard(source,sc,ev,l,mode,po);return dict(qualified=r['qualified'],reason=None)
 except mod.RouteRefused as e:return dict(qualified=False,reason=str(e))
def run(path):
 l,s,fs=capture(path);p=fs[0];q=next(x for x in p['events']if x['stage']=='selected_query');poles=q['poles'];po=options(poles)
 # Untampered actual route is positive in both (teacher-specific options added only as detached fixture).
 baseline={k:admitted(m,s,p['chronology'],p['events'],l,'source_qualified',po)for k,m in [('reviewed',old),('amended',new)]};req(all(x['qualified']for x in baseline.values()),'actual donor route baseline both')
 foreign=next(x for x in fs[2]['events']if x['stage']=='selected_query')['poles'][0]
 req(foreign['sha256']not in [x['sha256']for x in poles],'actual different source pole')
 # Mutation deliberately transmits a real other-source pole while retaining the two good cleanup receipts.
 # Test strict guard schema only; this NEVER occurred in live raw.
 sc=copy.deepcopy(p['chronology']);ev=copy.deepcopy(p['events']);po_bad=options([foreign]);ev=physical_edit(sc,ev,[foreign],po_bad,[0]);actual_sel=next(x for x in ev if x['stage']=='selected_query');actual_sel['q']=foreign;actual_sel['poles']=[foreign];actual_sel['indices']=[next(x for x in fs[2]['events']if x['stage']=='selected_query')['indices'][0]]
 stock={k:admitted(m,s,sc,ev,l,'stock',po_bad)for k,m in [('reviewed',old),('amended',new)]}
 req(stock['reviewed']['qualified'] and not stock['amended']['qualified'],'foreign forwarded stock pole counterexample closed')
 # Ordered case: keep original selected query, but change forwarded actual poles and
 # forge consistent chronology_prepared input hashes, same reported order flag.
 sc=copy.deepcopy(p['chronology']);ev=copy.deepcopy(p['events']);po_bad=options([foreign,poles[1]]);ev=physical_edit(sc,ev,[foreign,poles[1]],po_bad,[0,1])
 ordered={k:admitted(m,s,sc,ev,l,'source_qualified',po_bad)for k,m in [('reviewed',old),('amended',new)]};req(ordered['reviewed']['qualified'] and not ordered['amended']['qualified'],'foreign forwarded ordered pole counterexample closed')
 # Detached reshape mutation with exact raw tensor bytes and same row count.
 ro=types.SimpleNamespace(**{k:torch.zeros((12,2))for k in new.SOURCE_MEMORY_FIELDS},w_ca3_episode_links={},episode_trace_status=lambda i:'missing');pin=new.source_fingerprint(ro,l);req(new.assert_source_authority(ro,l,pin)==pin,'typed new source fingerprint');before=ro.w_ca3_sdr.numpy().tobytes();ro.w_ca3_sdr=ro.w_ca3_sdr.reshape(12,1,2);req(ro.w_ca3_sdr.numpy().tobytes()==before,'same bytes reshape fixture')
 try:new.assert_source_authority(ro,l,pin)
 except RuntimeError as e:reshape=dict(refused=True,reason=str(e))
 else:raise RuntimeError('same bytes shape mutation not refused')
 return dict(scope='actual donor source receipts used only in detached deliberately altered local copies; no native owner and no live failure claim',actual_donor_baseline=baseline,foreign_stock_mutation=stock,foreign_ordered_mutation=ordered,same_bytes_shape_mutation=reshape,reviewed_sha=hashlib.sha256((HERE/'reviewed_draft.py').read_bytes()).hexdigest(),amended_sha=hashlib.sha256((HERE/'reviewed_amended.py').read_bytes()).hexdigest())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);x=run(a.raw);a.out.write_text(json.dumps(x,indent=2));print(x)
