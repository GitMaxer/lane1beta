"""Detached exact native current-root/dual-group guard and Y527 raw replay."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y485.online import digest
def req(v,m):
 if not v:raise ValueError(m)
def fit(x):
 return {k:dict({kk:vv for kk,vv in v.items() if kk!='owner_sha'},report={kk:vv for kk,vv in v['report'].items() if kk!='seconds'}) for k,v in x.items()}
def run(oldpath,newpath):
 a=json.loads(oldpath.read_bytes());b=json.loads(newpath.read_bytes());guard=b['guard'];req(guard in ('full_control','dual'),'fixed guard mode')
 req(a['seed']==b['seed'] and a['status']==b['status'] and digest(fit(a['fit']))==digest(fit(b['fit'])),'same native FIT outputs excluding real time/full cross-owner metadata hash')
 req(a['physical_ticks']==b['physical_ticks'] and a['preview_ticks']==b['preview_ticks'],'same native committed/speculative count')
 if a['status']!='complete':return dict(seed=a['seed'],status=a['status'],guard=guard,committed=b['physical_ticks'],speculative=b['preview_ticks'])
 req(a['D_rng_sha']==b['D_rng_sha'] and a['D_projector_sha']==b['D_projector_sha'] and a['frozen_weight_sha']==b['frozen_weight_sha'],'same cross-run native RNG/projector/frozen weight')
 out=[];nt=ng=ns=0
 for x,y in zip(a['attempts'],b['attempts'],strict=True):
  req(x['source_name']==y['source_name'] and x['field_sha']==y['field_sha'] and digest(x['plans'])==digest(y['plans']),'same actual source and plan');arms={}
  for mode,old in x['arms'].items():
   new=y['arms'][mode];req(new['guard']==guard and old['start']==new['start'] and old['status']==new['status'] and old['field']==new['field'] and old['chain']==new['chain'] and digest(old['terminal'])==digest(new['terminal']) and old['route_ticks']==new['route_ticks'] and old['preview_ticks']==new['preview_ticks'],'same exact final field/terminal chain')
   req(old['baseline']==x['arms']['always_stock']['baseline'] and new['baseline']==y['arms']['always_stock']['baseline'],'same own complete arm baseline')
   snap=group=selected=full=0;ss=fs=gs=0.
   for r,s in zip(old['records'],new['records'],strict=True):
    tick=s['receipt']['decision']['tick'];req(r['pre']==s['pre'] and r['pre_rng']==s['pre_rng'] and r['snapshot_sha']==s['snapshot_sha'],'exact cross-run current native mutating-root snapshot, RNG, chemistry')
    req(all(digest(r[k])==digest(s[k]) for k in ('selected','receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal','lazy')),'same raw committed physical receipt and lazy selection')
    if mode=='always_stock':req(not s['candidates'] and s['group_verified'] is None and s['group_scope'] is None,'no always-stock previews');continue
    g=s['group_verified'];req(digest(g)==digest(dict(sha=s['pre_sha'],weight=b['frozen_weight_sha'],rng=s['pre_rng'],clock=[tick-1,tick-1],snapshot_sha=s['snapshot_sha'],source_unchanged=True,same_life=True)),'full complete owner before actual commit')
    scope=s['group_scope'];n=len(s['candidates']);req(digest(scope)==digest(dict(native_snapshot_contract='integrated.native_tick_snapshot.v2',no_external_callback=True,quiescent_credit=True,root_per_candidate_count=n,full_per_candidate_count=n if guard=='full_control' else 0,intermediate_full_scope='verified' if guard=='full_control' or not n else 'not_fully_observed',full_group_boundary=True,physical_authority=False)),'explicit dual-preview authority scope')
    group+=1;gs+=s['group_seconds']
    for cand,other in zip(r['candidates'],s['candidates'],strict=True):
     req(digest({k:v for k,v in cand.items() if k!='restored'})==digest({k:v for k,v in other.items() if k not in ('restored','guard_seconds','preview_scope')}),'exact evaluated speculative raw physical receipt and status/cost')
     req(digest(other['preview_scope'])==digest(dict(status='dual_preview_only',native_snapshot_contract='integrated.native_tick_snapshot.v2',physical_authority=False)),'preview never factual authority');st=other['restored'];req(st['snapshot_sha']==s['snapshot_sha'] and st['rng']==s['pre_rng'] and st['clock']==[tick-1,tick-1] and st['same_life'] is True,'per-candidate native current-root rollback')
     if guard=='full_control':
      req(st['sha']==s['pre_sha'] and st['weight']==b['frozen_weight_sha'],'per-candidate full control rollback');full+=1;fs+=other['guard_seconds']['full']
     else:req(st['sha'] is None and st['weight'] is None and other['guard_seconds']['full'] is None,'no fabricated full per-candidate evidence')
     snap+=1;ss+=other['guard_seconds']['snapshot']
    if s['selected'] is not None:
     hit=next(c for c in s['candidates'] if c['subset']==s['selected']);actual={k:s[k] for k in ('receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal')};req(digest(actual)==hit['sha'],'actual selected raw receipt parity');selected+=1
   nt+=snap;ng+=group;ns+=selected
   arms[mode]=dict(committed=new['route_ticks'],speculative=new['preview_ticks'],snapshot_exact=snap,group_full_exact=group,full_control_candidate_exact=full,selected_actual_exact=selected,field=new['field']['status'],field_error=new['field']['max_error'],snapshot_guard_sec=ss,per_candidate_full_sec=fs,group_guard_sec=gs,old_measured_sec=sum(r['preview_seconds']+r['actual_seconds'] for r in old['records']),new_measured_sec=sum(r['preview_seconds']+r['actual_seconds'] for r in new['records']),new_loop_wall_sec=new['wall_seconds'],new_full_arm_wall_sec=new['full_arm_wall_seconds'])
  out.append(dict(source=x['source'],field_sha=x['field_sha'],arms=arms))
 return dict(seed=a['seed'],status='complete',guard=guard,old_archive_sha=sha256(oldpath.read_bytes()).hexdigest(),new_archive_sha=sha256(newpath.read_bytes()).hexdigest(),old_D_rest_sha=a['D_rest_sha'],new_D_rest_sha=b['D_rest_sha'],same_cross_owner_sha=a['D_rest_sha']==b['D_rest_sha'],committed=b['physical_ticks'],speculative=b['preview_ticks'],snapshot_exact=nt,group_exact=ng,selected_actual_exact=ns,sources=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.old,a.new);a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
