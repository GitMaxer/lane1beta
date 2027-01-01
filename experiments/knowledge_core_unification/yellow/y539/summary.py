"""Independent portable replay of every actual source, field and decision receipt."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y511.audit import carrier
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,digest
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from ziwago.organism.trainer_handoff import data_sha256
from .audit import audit_arm,CarrierPolicy,strict_compare
from .bridge import receipt
from experiments.knowledge_core_unification.yellow.y488.carrier import serialize

def summarize(path,prior):
 raw=path.read_bytes();x=json.loads(raw);old=json.loads(prior.read_bytes());seed=x['seed'];body,m,states,src,fits,held=fixture(seed);assert x['same_support']==old['same_support'] and x['base_D_sha']==old['base_D_sha'];p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');A,B,D,Dfirst=p['A'],p['B'],p['D'],p['D_first'];assert data_sha256(D)==x['base_D_sha']
 ticks=sum(r['ticks'] for r in x['training']);attempts=0;scores=[];positive=x['same_support']['positive'];h=x['historical_A'];qA=QualifiedPacket.issue(m,key(src[0]['id']))
 if 'anchor' in h:ticks+=carrier(qA,h,h['anchor'],8,'anchor')['ticks']
 if 'carrier' in h:ticks+=carrier(qA,h,h['carrier'][0],8,'measured')['ticks']
 def read(r,W,label):
  nonlocal ticks,attempts
  _rows(r);ticks+=r['report']['physical_ticks'];attempts+=len(r['report']['rows'])
  for z in r['rows']:
   ss=torch.from_numpy(unpack(z['x']).copy())@W;assert data_sha256(ss)==z['scores_sha'] and int(ss.argmax())==z['winner'];scores.append(dict(label=label,case=z['id'],position=z['position'],sha=z['scores_sha']))
 read(x['A_original_baseline'],A,'A_original');read(x['fit']['B_stock'],B,'stock');read(x['fit']['B_prior'],A,'prior');read(x['fit']['D_committed'],Dfirst,'D_first')
 if 'D_joint' in x['fit']:read(x['fit']['D_joint'],D,'D_joint')
 for r in x['original_fit']:read(r['read'],D,'original_fit')
 record(body,'obs-'+src[1]['id'],src[1]['id'],states[src[1]['id']]);m=m.refresh();assert x['extension']['after_generation']==m.generation
 routeticks=spec=0;summary=[];ps=CarrierPolicy();codes=tuple(SimpleNamespace(**c) for c in x.get('codecs',[]));trees=x.get('trees',[])
 def native_panel(panel,label):
  rows=[]
  for r in panel['rows']:
   modes={}
   for mode,a in r['arms'].items():
    rd=a['read'];read(rd,D,label+'_'+mode);a0=rd['report']['rows'][0];meta=a['route']['meta'];modes[mode]=dict(output=a0['observed_output'],complete=a0['completed_correct'],eos=a0['learned_eos'],first=a0['decision_ids'][0] if a0['decision_ids'] else None,first_eventful=bool(rd['rows'] and rd['rows'][0]['event'] and rd['rows'][0]['native_eventful']),transport=None if meta is None else meta['status'])
   rows.append(dict(case=r['case']['id'],phase=r['case']['phase'],modes=modes))
  return dict(carrier_state=panel['carrier_state'],carrier_rng=panel['carrier_rng'],carrier_clock=panel['carrier_clock'],rows=rows)
 def arm(a,q,bp):
  nonlocal routeticks,spec
  rr=audit_arm(a,q,m,codes,trees,bp,x['frozen_weight_sha'],a['baseline'],x['D_clock']);rec=receipt(q,m,bp,rr);assert serialize(rec)==a['typed_receipt'] and digest({k:v for k,v in rr.items() if k!='values'})==digest(a['audit']);routeticks+=rr['committed'];spec+=rr['preview'];return dict(**{k:v for k,v in rr.items() if k!='values'},status=a['status'],branch_mass=a['spent'])
 for a in x['physical_attempts']:
  q=QualifiedPacket.issue(m,key(a['source']));assert q.packet.source_pin==a['source_pin'] and q.packet.h_sha==a['field_sha'];bp=make_plan(q.packet.h().reshape(2,128),codes,packet_pin=q.packet.source_pin,policy_pin=ps.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);r=dict(source=a['source'],support_per_zone=[sum(float(v)>0 for v in z) for z in q.packet.h().reshape(2,128)],nominal_batches=[len(z) for z in bp.batches],codec_widths=[c.k for c in codes],arms={});summary.append(r)
  for mode,doc in a['arms'].items():r['arms'][mode]=arm(doc,q,bp)
  if 'fit_panel' in a:r['selected']=a['selected'];r['fit']=native_panel(a['fit_panel'],'carrier_fit')
  if 'sham_fit_panel' in a:r['sham_fit']=native_panel(a['sham_fit_panel'],'sham_fit')
  if 'strict_reverse' in a:strict=strict_compare(a['arms']['preview_active'],a['arms']['preview_reverse']);assert digest(strict)==digest(a['strict_reverse']);r['strict_reverse']=strict
 for h in x.get('held_attempts',[]):
  for o in h['original']:read(o['read'],D,'original_held')
  q=QualifiedPacket.issue(m,key(h['source']));bp=make_plan(q.packet.h().reshape(2,128),codes,packet_pin=q.packet.source_pin,policy_pin=ps.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);r=next(r for r in summary if r['source']==h['source']);r['held_carrier']=arm(h['actual_carrier'],q,bp);r['held']=native_panel(h['panel'],'held');r['held_sham_carrier']=arm(h['sham_carrier'],q,bp);r['held_sham']=native_panel(h['sham_panel'],'held_sham');assert h['actual_carrier']['audit']['native_sha']==x['fit_seal']['actual_route_shas'][h['source']]
 return dict(seed=seed,status=x['status'],raw_sha=sha256(raw).hexdigest(),prior_sha=sha256(prior.read_bytes()).hexdigest(),replayed_same_D=True,replayed_same_source=True,original_refusal=old.get('robust_refused'),history=x['historical_A']['status'],positive_capacity=[len(v) for v in x['positive_native_branches']],B_restored_exact=x['B_restored_exact'],fit_gate=x.get('fit_gate',False),native_committed_ticks=ticks+routeticks,carrier_committed_ticks=routeticks,speculative_ticks=spec,speech_attempts=attempts,full_vocab_score_rows=len(scores),scores=scores,attempts=summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[summarize(x,a.prior/x.name) for x in a.inputs];a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
