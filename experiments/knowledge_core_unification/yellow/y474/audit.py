"""Audit exact source extension, causal native observations and FIT-only seal."""
import json, argparse
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y466.audit import _rows,unpack
from .run import fixture,key
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket

def audit(doc):
 body,m,states,sources,fits,held=fixture(doc['seed']);assert m.generation==doc['initial_generation']
 routes=0;maps={doc['initial_chart_sha']:(m.generation,{sources[0]['id']:QualifiedPacket.issue(m,key(sources[0]['id'])).packet.source_pin})}
 for i,ext in enumerate(doc['extension'],1):
  assert ext['before_generation']==m.generation and ext['before_epoch']==m.epoch and ext['record_count']==2 and ext['context_exact'] and ext['encoder_pin']==doc['encoder_pin']
  src=sources[i]['id']
  try:QualifiedPacket.issue(m,key(src))
  except ValueError:pass
  else:raise AssertionError('unobserved source unexpectedly admitted')
  record(body,'obs-'+src,src,states[src]);m=m.refresh();assert ext['after_generation']==m.generation and ext['after_epoch']==m.epoch
  assert len(ext['old'])==i
  for s,o in zip(sources[:i],ext['old'],strict=True):
   assert o['source']==s['id'] and o['exact'] and 0<=o['recovery_drift']<=2.1e-8 and o['source_pin']==QualifiedPacket.issue(m,key(s['id'])).packet.source_pin
  assert ext['new_source_pin']==QualifiedPacket.issue(m,key(src)).packet.source_pin
  assert len(ext['refusals'])==6 and all(r['refused'] and r['zero_physical_ticks'] and r['owner_rollback_exact'] for r in ext['refusals'])
  maps[ext['after_chart_sha']]=(m.generation,{s['id']:QualifiedPacket.issue(m,key(s['id'])).packet.source_pin for s in sources[:i+1]})
 for r in doc['transport']:
  gen,pins=maps[r['map_sha']];assert r['generation']==gen and r['source_pin']==pins[r['address'][5]] and r['status']=='source_chart';unpack(r['stock_pole']);unpack(r['mixed']);routes+=1
 for v in doc['fit'].values():_rows(v);assert v['fit']
 for v in doc['arms'].values():_rows(v);assert not v['fit']
 if doc['status']=='complete':
  assert len(doc['extension'])==2 and doc['seal']['fit_only'] and doc['seal']['held_candidates_not_tuned'] and doc['seal']['represented_norm']<=doc['seal']['exact_cap']+1e-7
  assert all(r['completed_correct'] for r in doc['fit']['C_repair'+str(doc['solves'][-1]['round'])]['report']['rows'])
 else:assert not doc['arms']
 geometry=None
 if 'margin_repair' in doc['arms']:
  groups={}
  ids={r['id']:r['source'] for r in held}
  for r in doc['arms']['margin_repair']['rows']:
   if r['position']==0 and r['event'] and r['native_eventful']:groups.setdefault(ids[r['id']],[]).append(unpack(r['x']).astype(float))
  assert len(groups)==3 and all(len(v)==2 for v in groups.values())
  within=max(np.linalg.norm(v[0]-v[1]) for v in groups.values());g=list(groups.values());cross=min(np.linalg.norm(x-y) for i,a in enumerate(g) for b in g[:i] for x in a for y in b)
  geometry=dict(max_within=float(within),min_cross=float(cross),ratio=None if cross==0 else float(within/cross))
 reads=list(doc['fit'].values())+list(doc['arms'].values())
 # Aggregate true elapsed physical per native case, including all refusals/missing events.
 ticks=sum(t['ticks'] for t in doc['training'])
 for v in reads:
  ticks+=sum(r.get('physical_ticks',r.get('tick_delta',0)) for r in v['report']['rows'])
 return dict(seed=doc['seed'],status=doc['status'],routes=routes,extensions=len(doc['extension']),refusals=sum(len(x['refusals']) for x in doc['extension']),training_ticks=sum(t['ticks'] for t in doc['training']),ticks=ticks,attempts=sum(len(v['report']['rows']) for v in reads),cap=doc.get('C_stock_cap'),geometry=geometry,solves=[{k:v for k,v in s.items() if k in ('round','status','reason','actual_norm','lower_norm','exact_cap','observed_joint_margins')} for s in doc['solves']],arms={k:dict(correct=sum(r['completed_correct'] for r in v['report']['rows']),old=sum(r['completed_correct'] for r in v['report']['rows'][:4]),new=sum(r['completed_correct'] for r in v['report']['rows'][4:]),eos=sum(r['learned_eos'] for r in v['report']['rows'])) for k,v in doc['arms'].items()})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('archives',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[audit(json.loads(x.read_text())) for x in a.archives];a.out.write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
