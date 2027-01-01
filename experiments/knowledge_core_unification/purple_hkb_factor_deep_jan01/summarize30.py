import json,statistics as st
from pathlib import Path
from collections import Counter
import itertools
from experiments.knowledge_core_unification.hkb.contract import require
def med(v):return st.median(list(v))
def load(p):return json.loads(Path(p).read_text())
def stats(files,strict=False):
 worlds=[load(p) for p in files];ph=[(w,p) for w in worlds for p in w['phases']];rows=[(w,p,r) for w,p in ph for r in p['rows']]
 def metrics(z):
  rr=[x[2] for x in z];return dict(n=len(rr),expected=sum(r['expected'] is not None for r in rr),correct=sum(r['correct'] for r in rr),false=sum(r['false'] for r in rr),separate_correct=sum(r['separate_correct'] for r in rr),separate_false=sum(r['separate_false'] for r in rr),status=dict(Counter(r['result']['status'] for r in rr)),median_factor_E2E_ms=med((r['factor_graph_ns']+r['dp_ns']+r['wire_ns'])/1e6 for r in rr),median_flat_E2E_ms=med((r['flat_graph_ns']+r['flat_enum_ns']+r['flat_wire_ns'])/1e6 for r in rr),median_receiver_ms=med(r['receiver_ns']/1e6 for r in rr),median_separate_ms=med(r['separate_ns']/1e6 for r in rr),median_factor_dp_us=med(r['dp_ns']/1e3 for r in rr),median_enum_us=med(r['enumeration_ns']/1e3 for r in rr),median_wire_B=med(r['frame_bytes'] for r in rr),max_wire_B=max(r['frame_bytes'] for r in rr),median_source_reads=med(r['source_reads'] for r in rr))
 by_mode={m:metrics(z) for m in sorted(set(w['mode'] for w,p,r in rows)) for z in [[(w,p,r) for w,p,r in rows if w['mode']==m]]}
 by_phase={k:metrics(z) for k in sorted(set(p['phase'] for w,p,r in rows)) for z in [[(w,p,r) for w,p,r in rows if p['phase']==k]]}
 by_kind={k:metrics(z) for k in sorted(set(r['kind'] for w,p,r in rows)) for z in [[(w,p,r) for w,p,r in rows if r['kind']==k]]}
 memory={f"{w['seed']}-{w['mode']}":w['phases'][-1]['memory'] for w in worlds}
 topology=[]
 for w,p,r in rows:
  if p['phase']=='initial' and r['kind'] in ('role_mix','context_mix','continuity_mix','switch_context'):
   topology.append(dict(seed=w['seed'],mode=w['mode'],kind=r['kind'],status=r['result']['status'],count=r['result']['count'],dp=r['dp'],enumeration=r['enumeration'],wire_B=r['frame_bytes'],source_reads=r['source_reads'],trace=r['trace'],dp_us=r['dp_ns']/1e3,enum_us=r['enumeration_ns']/1e3,loose=r.get('loose_context_diagnostic')))
 commits={}
 for m in by_mode:
  pp=[(w,p) for w,p in ph if w['mode']==m and p['local_sync_ns'] is not None];commits[m]=dict(n=len(pp),median_sync_ms=med(p['local_sync_ns']/1e6 for w,p in pp),median_full_ms=med(p['full_bootstrap_ns']/1e6 for w,p in pp),median_source_commit_ms=med(p['source_commit_ns']/1e6 for w,p in pp),all_external_once=all(not p['delta']['source_replayed'] for w,p in pp))
 # Same source roster and exact candidate semantics across carrier implementations.
 canonical={}
 for w,p,r in rows:
  k=(w['seed'],p['phase'],r['kind']);value=(p['source_roster_sha'],r['result'],r['expected'],r['source_reads'],r['unresolved_count'],r['cycles'],r['near_counts'])
  if k in canonical:require(value==canonical[k],'cross-carrier source/decision mismatch')
  canonical[k]=value
 return dict(worlds=len(worlds),total=metrics(rows),by_mode=by_mode,by_phase=by_phase,by_kind=by_kind,memory=memory,topology=topology,commits=commits,cross_carrier_parity=len(rows)-len(canonical))
def sem(f):
 def ev(e):
  j,i,v=e;v=dict(v);read=v.get('read')
  if read is not None:v['read']=dict(factual=read['factual'],address=read['geometry']['address'],status=read['geometry']['status'],proof=read['geometry']['proof'],levels=read['geometry']['levels'])
  return j,i,v
 return dict(result=f['result'],competition=f['competition'],layers=f['layers'],transitions=f['transitions'],source_evidence=tuple(map(ev,f['source_evidence'])),unresolved=f['unresolved'],cycles=f['cycles'])
def evidence_check(base,strict):
 files=sorted(Path(base).glob('example-802*.json' if strict else 'example-801*.json'));data={}
 for p in files:
  name=p.stem.split('-');seed=int(name[1]);mode=name[2];phase=name[3];kind='-'.join(name[4:]);k=(seed,phase,kind);x=sem(load(p));data.setdefault(k,{})[mode]=x
 n=0
 for k,by in data.items():
  vs=list(by.values());require(all(x==vs[0] for x in vs),'cross-carrier exact factual/pin/address/proof evidence mismatch');n+=len(vs)-1
 return dict(examples=len(files),matched_comparisons=n)
def numeric():
 vals=[load(p) for p in sorted(Path('.').glob('numeric-*.json'))];x=[]
 for v in vals:
  rows=v['score_rows'];p=v['path_rows'];x.append(dict(seed=v['seed'],mode=v['mode'],scores=len(rows),paths=len(p),factor_matrix_B=v['factor_matrix_B'],flat_float_B=v['flat_float_B'],flat_packed_B=v['flat_packed_B'],factor_score_us=med(r['factor_ns']/1e3 for r in rows),float_flat_score_us=med(r['flat_float_ns']/1e3 for r in rows),packed_flat_score_us=med(r['flat_int8_ns']/1e3 for r in rows),factor_path_graph_ms=med(r['factor_graph_ns']/1e6 for r in p),packed_flat_path_graph_ms=med(r['packed_flat_graph_ns']/1e6 for r in p),peak_examples=[r for r in p if r['factor_peak_B'] is not None]))
 return x
if __name__=='__main__':
 orig=sorted(Path('.').glob('world-801*.json'));strict=sorted(Path('final').glob('world-802*.json'));require(len(orig)==len(strict)==9,'all nine original and strict carrier arms required')
 a=stats(orig);b=stats(strict,True);require(a['worlds']==b['worlds']==9,'world count');require(a['total']['false']==b['total']['false']==0,'false current path')
 # Partial strict run before numerical proof fix: compare decision+endpoint only where complete.
 n=0
 for f in Path('.').glob('world-802*-persistent.json'):
  prior=load(f);final=load(Path('final')/f.name)
  if prior['phases'][-1]['phase']=='same_cas_aba':
   for p,z in zip(prior['phases'],final['phases']):
    for r,s in zip(p['rows'],z['rows']):
     require(r['kind']==s['kind'] and r['result']==s['result'] and r['near_counts']==s['near_counts'],'canonical hardening changed held candidate/gate');n+=1
 out=dict(loose_diagnostic=a,strict=b,original_cross_source_evidence=evidence_check('.',False),strict_cross_source_evidence=evidence_check('final',True),numerical_hardening_preexisting_decision_replay=n,numeric=numeric())
 Path('aggregate.json').write_text(json.dumps(out,indent=1,sort_keys=True));print(json.dumps(dict(loose=a['total'],strict=b['total'],cross=a['cross_carrier_parity']+b['cross_carrier_parity'],strict_examples=out['strict_cross_source_evidence'],numeric=out['numeric'],decision_replay=n),indent=1))
