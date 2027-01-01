"""Independent actual Y540 native replay and exact full-vocab score audit."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture
from experiments.knowledge_core_unification.yellow.y466.capture import key,norm_delta
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,digest
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y488.carrier import serialize
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y539.audit import audit_arm,CarrierPolicy,strict_compare
from experiments.knowledge_core_unification.yellow.y539.bridge import receipt
from .native import physical_digest

def run(path,prior):
 raw=path.read_bytes();x=json.loads(raw);old=json.loads(prior.read_bytes());p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');A,B,D,Dfirst=p['A'],p['B'],p['D'],p['D_first'];sp=torch.load(path.parent/'fit_28233.candidate_local.pt',weights_only=False,map_location='cpu');s=x['sealed_projectors'];cols=sp['columns'];C=D.clone();C[:,cols]=sp['candidate_columns'];u=np.random.default_rng(s['seed']).normal(size=tuple(C[:,cols].shape));u*=s['delta']/np.linalg.norm(u);S=D.clone();S[:,cols]=(D[:,cols].double()+torch.from_numpy(u.copy())).float();W={'D':D,'C':C,'S':S};assert all(data_sha256(w)==s[k] for k,w in W.items()) and data_sha256(D)==old['base_D_sha'];assert abs(norm_delta(S,D)-norm_delta(C,D))<=1e-6 and norm_delta(C,A)<=norm_delta(B,A)
 body,m,states,src,fits,held=fixture(x['seed']);record(body,'obs-'+src[1]['id'],src[1]['id'],states[src[1]['id']]);m=m.refresh();assert x['extension']['after_generation']==m.generation and x['same_support']==old['same_support'];cs=tuple(SimpleNamespace(**c) for c in x['codecs']);trees=x['trees'];pol=CarrierPolicy();ticks=sum(v['ticks'] for v in x['training']);routes=spec=attempts=0;scores=[]
 def read(r,w,label):
  nonlocal ticks,attempts
  _rows(r);ticks+=r['report']['physical_ticks'];attempts+=len(r['report']['rows'])
  for z in r['rows']:
   score=torch.from_numpy(unpack(z['x']).copy())@w;assert data_sha256(score)==z['scores_sha'] and int(score.argmax())==z['winner'];scores.append(dict(label=label,case=z['id'],position=z['position'],sha=z['scores_sha']))
  return [dict(id=z['case_id'],output=z['observed_output'],complete=z['completed_correct'],eos=z['learned_eos'],first=z['decision_ids'][0] if z['decision_ids'] else None,first_eventful=bool(next((rr['event'] and rr['native_eventful'] for rr in r['rows'] if rr['id']==z['case_id'] and rr['position']==0),False))) for z in r['report']['rows']]
 read(x['A_original_baseline'],A,'A_original');read(x['fit']['B_stock'],B,'stock');read(x['fit']['B_prior'],A,'prior');read(x['fit']['D_committed'],Dfirst,'D_first')
 if 'D_joint' in x['fit']:read(x['fit']['D_joint'],D,'D_joint')
 result=dict(seed=x['seed'],status=x['status'],raw_sha=sha256(raw).hexdigest(),prior_sha=sha256(prior.read_bytes()).hexdigest(),B_restored_exact=x['B_restored_exact'],sealed_projectors=s,fit_gate=x.get('fit_gate',False),original_fit={},route_fit=[],held=[])
 for k,v in x['original_fit'].items():result['original_fit'][k]=read(v['read'],W[k],k+'_original_fit')
 def panel(z,label):
  o={}
  for k,r in z.items():
   assert k in W;o[k]=dict(state=r['state'],rng=r['rng'],clock=r['clock'],rows=[])
   for a in r['rows']:
    row=dict(case=a['case']['id'],phase=a['case']['phase'],modes={});o[k]['rows'].append(row)
    for mode,c in a['arms'].items():row['modes'][mode]=read(c['read'],W[k],k+'_'+label+'_'+mode)[0]
  assert len({(tuple(v['clock']),v['rng']) for v in o.values()})==1
  return o
 def physical(a,q,bp,prior_arm):
  nonlocal routes,spec
  r=audit_arm(a,q,m,cs,trees,bp,a['replay_weight_sha'],a['baseline'],x['D_clock']);assert digest({k:v for k,v in r.items() if k!='values'})==digest(a['audit']) and serialize(receipt(q,m,bp,r))==a['typed_receipt'];assert physical_digest(a)==physical_digest(prior_arm)==a['physical_digest']==a['prior_physical_digest'];routes+=r['committed'];spec+=r['preview'];return dict(**{k:v for k,v in r.items() if k!='values'},branch_mass=a['spent'],physical_digest=a['physical_digest'],prior_native_sha=a['prior_native_sha'],current_native_sha=r['native_sha'])
 def group(a,q,bp,prior_arm,label,expected):
  out={};comp=set();rng=set();clock=set();pd=set()
  for name,z in a.items():
   assert z['physical']['projector_sha']==s[name];comp.add(z['physical']['post_complement_sha']);rng.add(z['physical']['post_rng_sha']);clock.add(tuple(z['physical']['post_clock']));pd.add(z['physical']['physical_digest']);out[name]=dict(physical=physical(z['physical'],q,bp,prior_arm),panel=panel({name:z['panel']},label)[name],post_complement_sha=z['physical']['post_complement_sha'])
  assert (len(comp)==len(rng)==len(clock)==len(pd)==1)==expected
  return out
 for a in x['route_fit']:
  olda=next(v for v in old['physical_attempts'] if v['source']==a['source']);q=QualifiedPacket.issue(m,key(a['source']));bp=make_plan(q.packet.h().reshape(2,128),cs,packet_pin=q.packet.source_pin,policy_pin=pol.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);r=dict(source=a['source'],replays=group(a['replays'],q,bp,olda['arms'][olda['selected']],'fit',a['strict_complement']),strict_complement=a['strict_complement']);result['route_fit'].append(r)
 if x.get('fit_gate'):
  assert x['fit_seal']['no_held_tuning'] and x['fit_seal']['fixed_candidate']==s['C'];result['original_held']={k:read(v['read'],W[k],k+'_original_held') for k,v in x['original_held'].items()}
  for a in x['held']:
   olda=next(v for v in old['physical_attempts'] if v['source']==a['source']);q=QualifiedPacket.issue(m,key(a['source']));bp=make_plan(q.packet.h().reshape(2,128),cs,packet_pin=q.packet.source_pin,policy_pin=pol.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);v=dict(source=a['source'],replays=group(a['replays'],q,bp,olda['arms'][olda['selected']],'held',a['strict_complement']),reverse=group(a['reverse'],q,bp,olda['arms']['preview_reverse'],'held_sham',a['strict_reverse_complement']),strict_reverse={name:strict_compare(a['replays'][name]['physical'],a['reverse'][name]['physical']) for name in W});assert digest(v['strict_reverse'])==digest(a['strict_reverse']);result['held'].append(v)
 else:assert not x['held']
 result.update(native_committed_ticks=ticks+routes,carrier_committed_ticks=routes,speculative_ticks=spec,speech_attempts=attempts,full_vocab_score_rows=len(scores),scores=scores);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.archive,a.prior);a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
