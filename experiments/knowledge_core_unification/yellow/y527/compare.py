"""Reproduce exact Y522 raw committed/preview prefix and independently replay
Y526 proof using *archived* baseline candidate data (post-seal, no intervention)."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select
from experiments.knowledge_core_unification.yellow.y509.budget import certify,verify
def req(v,m):
 if not v:raise ValueError(m)
def run(oldpath,newpath):
 a=json.loads(oldpath.read_bytes());b=json.loads(newpath.read_bytes())
 req(a['seed']==b['seed'],'same prospective seed');req(a['status']==b['status'],'same FIT admission status')
 def fit(x):return {k:dict({kk:vv for kk,vv in v.items() if kk!='owner_sha'},report={kk:vv for kk,vv in v['report'].items() if kk!='seconds'}) for k,v in x.items()}
 req(digest(fit(a['fit']))==digest(fit(b['fit'])),'same actual FIT observations, cross-run owner SHA/real observed_at and wall seconds not comparable')
 if a['status']!='complete':
  req(a['physical_ticks']==b['physical_ticks'],'same native FIT refusal physical counts');return dict(seed=a['seed'],status=a['status'],old_committed=a['physical_ticks'],new_committed=b['physical_ticks'],old_preview=0,new_preview=0)
 req(a['D_rng_sha']==b['D_rng_sha'] and a['D_projector_sha']==b['D_projector_sha'] and a['frozen_weight_sha']==b['frozen_weight_sha'],'same exact D-rest RNG/projector/frozen weights; full owner training timestamps differ across processes')
 output=[]
 for x,y in zip(a['attempts'],b['attempts'],strict=True):
  req(x['source_name']==y['source_name'] and x['field_sha']==y['field_sha'] and digest(x['plans'])==digest(y['plans']),'same packet and plan identity');bp=y['plans']['fixed'];masses=[[z['mass'] for z in col] for col in bp['batches']];arms={}
  for mode,old in x['arms'].items():
   new=y['arms'][mode];req(old['baseline']==x['arms']['always_stock']['baseline'] and new['baseline']==y['arms']['always_stock']['baseline'] and old['start']==new['start'],'exact within-owner arm baselines and same cross-run clock');req(new['route_ticks']<=old['route_ticks'],'no additional committed route ticks')
   nskip=npreview=0
   for i,(r,s) in enumerate(zip(old['records'],new['records'])):
    req(r['pre']==s['pre'] and r['pre_rng']==s['pre_rng'] and r['snapshot_sha']==s['snapshot_sha'],'exact current owner and snapshot prefix')
    req(all(digest(r[k])==digest(s[k]) for k in ('selected','receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal')),'same selected and actual raw physical receipt')
    if mode=='always_stock':req(not s['candidates'] and s['lazy'] is None,'no always stock preview');continue
    ix={tuple(c['subset']):c for c in r['candidates']};specs=[];cur=[0,0] if i==0 else r0['receipt']['cursor']
    for ss,c in ix.items():
     mass=sum((Fraction(*masses[z][cur[z]]) for z in ss),Fraction());specs.append(dict(subset=ss,mass=(mass.numerator,mass.denominator)))
    tested=[]
    def preview(spec):
     c=ix[spec['subset']];tested.append(c);return c
    winner,proof=lazy_select(specs,preview);req(digest(proof)==digest(s['lazy']),'exact lazy lower-bound replay')
    for cand,other in zip(tested,s['candidates'],strict=True):
     req(cand['restored']['sha']==r['pre_sha'] and other['restored']['sha']==s['pre_sha'],'each actual full owner restored exactly in its own run')
     req(digest({k:v for k,v in cand.items() if k!='restored'})==digest({k:v for k,v in other.items() if k!='restored'}) and {k:v for k,v in cand['restored'].items() if k!='sha'}=={k:v for k,v in other['restored'].items() if k!='sha'},'exact speculative physical receipts and owner-local rollback, cross-run RNG/clock/weight')
    req(s['selected']==(winner['subset'] if winner else None),'same deterministic selected subset')
    nskip+=len(proof['skipped']);npreview+=len(tested);r0=r
   req(npreview==new['preview_ticks'],'exact speculative count')
   if new['status']=='terminal_budget_refusal':
    t=new['terminal'];req(verify(t) and t['status']=='terminal_budget_refusal' and t['cursor']==new['cursor'] and t['spent']==new['spent'] and digest(t['masses'])==digest(masses) and digest(t['budget'])==digest(bp['budget']),'exact fixed-plan terminal proof')
    req(old['field']['status']==new['field']['status']=='refused','terminal proof never precludes original completion')
   else:
    req(new['status']==old['status'] and new['route_ticks']==old['route_ticks'] and new['field']==old['field'] and new['chain']==old['chain'],'same completed/horizon terminal exact field and chain')
   oldsec=sum(r['preview_seconds']+r['actual_seconds'] for r in old['records']);newsec=sum(r['preview_seconds']+r['actual_seconds'] for r in new['records'])
   arms[mode]=dict(old_status=old['status'],new_status=new['status'],old_committed=old['route_ticks'],new_committed=new['route_ticks'],old_preview=old['preview_ticks'],new_preview=new['preview_ticks'],skipped=nskip,field=new['field']['status'],field_error=new['field']['max_error'],old_measured_seconds=oldsec,new_measured_seconds=newsec,new_loop_wall_seconds=new['wall_seconds'])
  output.append(dict(source=x['source'],field_sha=x['field_sha'],arms=arms))
 return dict(seed=a['seed'],status='complete',cross_owner_sha_equal=a['D_rest_sha']==b['D_rest_sha'],old_D_rest_sha=a['D_rest_sha'],new_D_rest_sha=b['D_rest_sha'],old_archive_sha=sha256(oldpath.read_bytes()).hexdigest(),new_archive_sha=sha256(newpath.read_bytes()).hexdigest(),old_committed=a['physical_ticks'],new_committed=b['physical_ticks'],old_preview=a['preview_ticks'],new_preview=b['preview_ticks'],sources=output)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.old,a.new);a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
