import json,statistics as st
from pathlib import Path
from collections import Counter
from experiments.knowledge_core_unification.hkb.contract import require
def med(v):return st.median(list(v))
def load(p):return json.loads(Path(p).read_text())
def stats(rows):
 rr=[x[2] for x in rows]
 return dict(n=len(rr),expected=sum(r['expected'] is not None for r in rr),correct=sum(r['correct'] for r in rr),false=sum(r['false'] for r in rr),same_context_correct=sum(r['same_context_correct'] for r in rr),same_context_false=sum(r['same_context_false'] for r in rr),naive_correct=sum(r['naive_correct'] for r in rr),naive_false=sum(r['naive_false'] for r in rr),status=dict(Counter(r['result']['status'] for r in rr)),median_factor_E2E_ms=med((r['factor_graph_ns']+r['dp_ns']+r['wire_ns'])/1e6 for r in rr),median_packed_E2E_ms=med((r['packed_flat_graph_ns']+r['flat_enum_ns']+r['flat_wire_ns'])/1e6 for r in rr),median_receiver_ms=med(r['receiver_ns']/1e6 for r in rr),median_dp_us=med(r['dp_ns']/1e3 for r in rr),median_enum_us=med(r['enum_ns']/1e3 for r in rr),median_wire_B=med(r['wire_B'] for r in rr),max_wire_B=max(r['wire_B'] for r in rr),median_source_reads=med(r['source_reads'] for r in rr),max_bridge_reads=max(r['bridge_reads'] for r in rr))
def sem_read(v):
 if v is None:return None
 return dict(factual=v['factual'],address=v['geometry']['address'],status=v['geometry']['status'],proof=v['geometry']['proof'],levels=v['geometry']['levels'])
def sem(f):
 source=[];bridges=[]
 for j,i,v in f['source_evidence']:
  v=dict(v);v['read']=sem_read(v['read']);source.append((j,i,v))
 for k,v in f['bridge_evidence']:
  v=dict(v);v['read']=sem_read(v['read']);bridges.append((k,v))
 return dict(result=f['result'],competition=f['competition'],layers=f['layers'],transitions=f['transitions'],source_evidence=source,bridge_evidence=bridges,bridge_roster=f['bridge_roster'],bridge_roster_sha=f['bridge_roster_sha'],excluded=f['excluded'],unresolved=f['unresolved'],cycles=f['cycles'])
def evidence_check():
 files=sorted(Path('.').glob('example-803*.json'));data={}
 for p in files:
  name=p.stem.split('-');seed=int(name[1]);mode=name[2];phase=name[3];kind='-'.join(name[4:]);k=(seed,phase,kind);x=sem(load(p));data.setdefault(k,{})[mode]=x
 n=0
 for k,by in data.items():
  vs=list(by.values());require(all(x==vs[0] for x in vs),'cross-carrier exact factual/pin/address/proof mismatch');n+=len(vs)-1
 return dict(examples=len(files),matched_comparisons=n)
def aggregate(files):
 worlds=[load(p) for p in files];ph=[(w,p) for w in worlds for p in w['phases']];rows=[(w,p,r) for w,p in ph for r in p['rows']]
 by_mode={m:stats([(w,p,r) for w,p,r in rows if w['mode']==m]) for m in sorted(set(w['mode'] for w,p,r in rows))}
 by_phase={k:stats([(w,p,r) for w,p,r in rows if p['phase']==k]) for k in sorted(set(p['phase'] for w,p,r in rows))}
 by_kind={k:stats([(w,p,r) for w,p,r in rows if r['kind']==k]) for k in sorted(set(r['kind'] for w,p,r in rows))}
 updates={}
 for m in by_mode:
  pp=[(w,p) for w,p in ph if w['mode']==m and p['local_sync_ns'] is not None];updates[m]=dict(n=len(pp),median_sync_ms=med(p['local_sync_ns']/1e6 for w,p in pp),median_full_factor_plus_bridge_ms=med((p['full_factor_bootstrap_ns']+p['full_bridge_bootstrap_ns'])/1e6 for w,p in pp),median_full_bridge_roster_ms=med(p['full_bridge_bootstrap_ns']/1e6 for w,p in pp),median_source_commit_ms=med(p['source_commit_ns']/1e6 for w,p in pp),all_external_once=all(not p['delta']['source_replayed'] for w,p in pp))
 canonical={}
 for w,p,r in rows:
  k=(w['seed'],p['phase'],r['kind']);value=(p['source_roster_sha'],p['bridge_roster_sha'],p['bridge_records'],r['result'],r['expected'],r['source_reads'],r['bridge_reads'],r['unresolved_count'],r['cycles'],r['near_counts'],r['excluded'])
  if k in canonical:require(value==canonical[k],'cross-carrier source/bridge/decision mismatch')
  canonical[k]=value
 top=[]
 for w,p,r in rows:
  if p['phase']=='initial' and r['kind'] in ('role_mix','context_mix','switch01','two_switches012','shortcut02','alias_wrong_object'):
   top.append(dict(seed=w['seed'],mode=w['mode'],kind=r['kind'],result=r['result'],same_context=r['same_context'],naive=r['naive'],dp=r['dp'],enumeration=r['enumeration'],wire_B=r['wire_B'],source_reads=r['source_reads'],bridge_reads=r['bridge_reads'],trace=r['trace'],dp_us=r['dp_ns']/1e3,enum_us=r['enum_ns']/1e3))
 memory=dict(median_bridge_records=med(p['memory']['records'] for w,p in ph),max_bridge_records=max(p['memory']['records'] for w,p in ph),median_bridge_manifest_B=med(p['memory']['manifest_B'] for w,p in ph),max_bridge_manifest_B=max(p['memory']['manifest_B'] for w,p in ph),median_bridge_heap_B=med(p['memory']['bridge_metadata_heap_B'] for w,p in ph),max_bridge_heap_B=max(p['memory']['bridge_metadata_heap_B'] for w,p in ph),last={f"{w['seed']}-{w['mode']}":w['phases'][-1]['memory'] for w in worlds})
 separation=dict(factor_roster_unchanged_arms=sum(len({p['source_roster_sha'] for p in w['phases']})==1 for w in worlds),bridge_roster_distinct_per_arm={f"{w['seed']}-{w['mode']}":len({p['bridge_roster_sha'] for p in w['phases']}) for w in worlds},numeric_reuse_all=sum(all(p['delta']['factor']['numeric_reuse'].values()) and p['delta']['factor']['affected']==0 for w,p in ph if p['delta'] is not None),M_directory_changes=sum(p['state'][1:]!=w['phases'][i-1]['state'][1:] for w in worlds for i,p in enumerate(w['phases']) if i>0))
 return dict(worlds=len(worlds),total=stats(rows),by_mode=by_mode,by_phase=by_phase,by_kind=by_kind,updates=updates,memory=memory,topology=top,separation=separation,cross_carrier_parity=len(rows)-len(canonical))
def supplement():
 files=sorted(Path('.').glob('supplement-803*.json'));vals=[load(p) for p in files]
 return dict(worlds=len(vals),n=sum(len(p['rows']) for w in vals for p in w['phases']),rows=[dict(seed=w['seed'],mode=w['mode'],phase=p['phase'],rows=p['rows']) for w in vals for p in w['phases']])
if __name__=='__main__':
 files=sorted(Path('.').glob('world-803*.json'));require(len(files)==9,'all nine actual primary carrier arms required')
 for p in files:require(load(p)['phases'][-1]['phase']=='same_cas_bridge_aba','incomplete actual primary carrier arm')
 a=aggregate(files);require(a['total']['false']==0,'false current bridge candidate');s=supplement();require(s['worlds']==2 and s['n']==64,'incomplete fresh supplement')
 out=dict(primary=a,source_proof_examples=evidence_check(),supplement=s);Path('aggregate.json').write_text(json.dumps(out,indent=1,sort_keys=True));print(json.dumps(dict(total=a['total'],cross=a['cross_carrier_parity'],updates=a['updates'],memory={k:v for k,v in a['memory'].items() if k!='last'},source_proof_examples=out['source_proof_examples'],supplement_n=s['n']),indent=1))
