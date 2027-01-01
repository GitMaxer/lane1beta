"""Independent actual Y611 numeric refusal lattice certificate; local full
witness optional, portable aggregate only. No native tick or new action.
"""
import argparse,json,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from .lattice import solve,need,Q

def run(raw_path,audit_path,local_full=None):
 bytes_=raw_path.read_bytes();doc=json.loads(bytes_);audit=json.loads(audit_path.read_text());sha=hashlib.sha256(bytes_).hexdigest();need(doc['seed']==28671 and doc['status']=='complete_paired_attempt' and audit['raw_sha']==sha and audit['full_route_pair_exact'],'previous independently audited actual Y611 pilot scope');w=world(doc['seed']+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=doc['seed']);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));h=q.packet.h();need(q.packet.h_sha==doc['h_sha'] and q.packet.source_pin==doc['source_pin'],'actual original typed source h');tt=[tree(t) for t in doc['trees']];out=[];full=[]
 for row in doc['arms']['event_marginal']['records']:
  if row['reason']!='stock_branch_inverse_refusal':continue
  z=row['nominated_zone'];raw=row['stock_probe']['raw'];de=raw['receipt']['deliveries'][z];rec=raw['receipt'];need(z==1 and de['status']=='numeric_refusal' and de['mass']==[0,1] and not np.any(unpack(de['configured'])) and not np.any(unpack(de['realized'])) and rec['reason'][z]=='numeric_refusal','actual zero-dose exact numeric refusal, not measured inverse or local tonic');need(de['base']['sha']==raw['branch_rows'][z]['raw_input']['sha'],'actual current observed branch input base bytes')
  p=row['bound_plan'];mp=row['bound_mapping'];b=p['batches'][z][0];target=rec['decision']['targets'][z];need(eq(b['correct'],target),'exact existing archived current nominal target');src=tuple(row['panel']['requested']);need(src==(62,),'fixed actual original pending facet62');lookup={(zz,j+k):(i,k) for i,(zz,j) in enumerate(zip(mp['facet_zone'],mp['facet_offset'],strict=True)) for k in range(4)};entries={e:(branch,gain) for branch,e,gain in valid(tt[z])};channels=[]
  for pos,kb,e in zip(b['positions'],b['branches'],b['electrodes'],strict=True):
   i,j=lookup[z,pos];branch,gain=entries[e];need(i==62 and h[i,j]>0 and p['gains'][z][kb]==gain and p['electrodes'][z][kb]==e,'actual original whole facet native branch/electrode/gain mapping');channels.append(dict(fact=[i,j],electrode=e,branch=branch,gain=gain,value=float(h[i,j])))
  base=unpack(de['base']);target0=unpack(target);_,info=allocate(base,target0,radius=16);need(info['status']=='unmatched','independent exact prior Y440 radius16 solver refusal (no bounded unknown)');full_units=F(*p['nominal'])*Q;remaining=F(*row['bound_suffix']['remaining_budget'])*Q;need(full_units.denominator==remaining.denominator==1,'actual original global Q22 budget')
  cert=solve(base,target0,channels,p['scale'],p['branch_tol'],int(full_units),int(remaining));need(cert['old_target_sha']==target['sha'] and cert['actual_base_sha']==de['base']['sha'],'archived exact raw base and old nominal target pins');full.append(dict(tick=row['tick'],zone=z,plan_sha=p['identity'],stock_probe_sha=row['stock_probe']['sha'],proof=cert));blocked=[dict(fact=c['fact'],electrode=c['electrode'],branch=c['branch'],admissible_interval=c['admissible_interval'],admissible_count=c['admissible']['candidate_count'],admissible_exact_count=c['admissible']['exact_count'],generous_interval=c['generous_interval'],generous_count=c['generous']['candidate_count'],generous_exact_count=c['generous']['exact_count'],generous_parity_certificate=c['generous']['parity_certificate']) for c in cert['rows'] if c['admissible']['exact_count']==0]
  out.append(dict(tick=row['tick'],zone=z,actual_historical_stock_probe_sha=row['stock_probe']['sha'],old_plan_sha=p['identity'],old_target_sha=target['sha'],actual_base_sha=de['base']['sha'],old_current_Q22_units=cert['old_current_units'],old_full_pending_Q22_units=cert['old_full_pending_units'],remaining_global_Q22_units=cert['remaining_global_units'],actual_old_Y440_radius16=info['status'],exact_same_total_feasible=cert['optimization']['same_total_feasible'],exact_nonincrease_total_feasible=cert['optimization']['nonincrease_feasible'],status=cert['status'],blocked_channels=blocked,generous_superset_proved_impossible=cert['generous_superset_proved_impossible'],full_local_proof_sha=cert['sha'],physical_authority=False))
 need(len(out)==5,'all actual archived numeric refusals retained')
 result=dict(previous_actual_seed=doc['seed'],prior_raw_sha=sha,actual_numeric_refusals=len(out),exact_radius16_prior_unmatched=sum(x['actual_old_Y440_radius16']=='unmatched' for x in out),exact_same_total_feasible=sum(x['exact_same_total_feasible'] is True for x in out),exact_nonincrease_feasible=sum(x['exact_nonincrease_total_feasible'] is True for x in out),generous_superset_proved_impossible=sum(x['generous_superset_proved_impossible'] for x in out),bounded_unknown=sum(x['status']=='bounded_unknown' for x in out),observations=out,additional_native_ticks=0,old_plan_unchanged=True,old_radius16_unchanged=True,physical_authority=False)
 if local_full is not None:local_full.write_text(json.dumps(full,indent=2)+'\n')
 return dict(result,sha=digest(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('audit',type=Path);p.add_argument('--local-full',type=Path);a=p.parse_args();print(json.dumps(run(a.raw,a.audit,a.local_full),indent=2))
