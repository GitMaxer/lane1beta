"""Detached same-current Y620 failure localization. No native execution, no authority."""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y620.audit_carrier import audit_four
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y563.audit import tree
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y611.prior import proposal_panel,verify_binding
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,unpair
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from ziwago.config import USNeuronCfg

def need(ok,msg):
 if not ok:raise ValueError(msg)

def audit(pth):
 data=pth.read_bytes();doc=json.loads(data);need(doc['seed']==28693 and doc['status']=='robust_or_physical_refused' and doc['robust_refused']=='one_or_more_source_physical_support_refused','precise repeated owner refusal');b,m,st,src,fits,held=fixture(doc['seed']);record(b,'obs-'+src[1]['id'],src[1]['id'],st[src[1]['id']]);m=m.refresh();out=dict(scope='detached actual stock gap and residual nominal feasibility; no physical authority, no held outcomes',raw_sha=sha256(data).hexdigest(),seed=doc['seed'],sources=[],default_cfg_not_archived=True)
 cfg=USNeuronCfg();slope_bound=cfg.dt/cfg.c_m;guard=.0002+1e-10
 for a in doc['sources_fit']:
  q=QualifiedPacket.issue(m,key(a['source']));r=a['attempts']['preview_stock']['physical'];audit_four(r,q,m);tt=[tree(t) for t in r['trees']];g=choose(q.validate(m).h()>0,tuple(len(valid(t)) for t in tt),safety(r['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.);rows=r['segment']['records'];op=[(i,x,c) for i,x in enumerate(rows) for c in x['candidates'] if 0 in c['subset']];need(len(op)==1,'one actual pending zone0 opportunity per source');i,row,can=op[0];rr=can['raw']['receipt'];need(can['subset']==[0] and can['status']=='refused' and rr['reason'][0]=='missing_current_event' and rr['deliveries'][0]['status']=='exact' and all(safety(row['pre_chemistry'])) and rr['frame']['active']==row['shadow']['raw']['receipt']['frame']['active'],'same safe exact branch and actual current route, event-only refusal');lr=can['raw']['local_rows'][0];gap=(unpack(lr['native_v_s_pre_reset']).astype('f4')-unpack(lr['native_theta_eff']).astype('f4')).reshape(-1);need(not np.any(unpack(lr['native_s'])) and not rr['events'][0],'actual stock zero spikes/current event');src0=unpack(rr['frame']['source']);shadow_src=unpack(row['shadow']['raw']['receipt']['frame']['source']);stocksrc=unpack(rr['frame']['source']);other=next(z for z in rr['frame']['active'] if z!=0)
  u=unpack(rr['deliveries'][0]['realized']).reshape(-1);meas=np.asarray(can['raw']['measured_branch'][0]);want=u[list(p.electrodes[0])].astype('f8')*np.asarray(p.gains[0]);err=float(np.max(abs(meas-want)));need(err<=p.branch_tol,'actual independent numerical branch readback error');l=begin(q,m,r['baseline_clock'][0],p.budget,p.scale);l=append_epoch(q,m,l,g,p,[x['receipt'] for x in rows[:i]]) if i else l;v,seen=validate(q,m,l);panel=proposal_panel(q,m,l,tt,tuple(row['safe']));cur=dict(owner_sha=row['pre_sha'],root_sha=row['snapshot_sha'],clock=[l.next_tick-1]*2);need(panel['tick']==rr['frame']['tick'] and panel['requested_coordinates']==4,'only exact pending whole facet')
  choices=[]
  for cc in panel['candidates']:
   z=cc['zone'];item=dict(zone=z,current_mass_units=cc['current_mass_units'],full_mass_units=cc['full_mass_units'],in_actual_stock_route=z in rr['frame']['active'],own_stock_event=row['shadow']['raw']['receipt']['events'][z])
   if item['in_actual_stock_route']:
    n=stamp(dict(panel_sha=panel['sha'],owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,selected=cc,physical_authority=False));built,pp,ps,bound=verify_binding(q,m,l,tt,tuple(row['safe']),tuple(rr['frame']['active']),cur,panel,n);item.update(actual_route_structural_binding=True,pending_count=bound['pending_count'],remaining_nominal=bound['remaining_nominal'],remaining_ticks=bound['remaining_ticks'],new_plan_sha=pp.identity)
   choices.append(item)
  other_local=row['shadow']['raw']['local_rows'][other];other_gap=(unpack(other_local['native_v_s_pre_reset']).astype('f4')-unpack(other_local['native_theta_eff']).astype('f4')).reshape(-1);later_diagnostic_event_ticks=sum(any(x['shadow']['raw']['receipt']['events']) for x in rows[i+1:]);out['sources'].append(dict(source=a['source'],tick=rr['frame']['tick'],prefix_committed=i,prior_measured=int(seen.sum()),other_stock_gap_max=float(max(other_gap)),archival_later_stock_event_ticks_diagnostic_only=later_diagnostic_event_ticks,prior_measured_sha=l.measured['sha'],pending_coordinates=int(((q.packet.h()>0)&~seen).sum()),current_original_branch_mass=rr['deliveries'][0]['mass'],actual_branch_error=err,actual_chemistry_safe=True,native_stock_zero_spikes=True,actual_stock_route=rr['frame']['active'],other_zone=other,zone0_gap_min=float(min(gap)),zone0_gap_max=float(max(gap)),zone0_own_mesh_source_count=int((src0==0).sum()),other_zone_stock_shadow_spikes=int(unpack(row['shadow']['raw']['receipt']['frame']['spikes'])[other].sum()),other_zone_stock_shadow_own_mesh_count=int((shadow_src==other).sum()),other_zone_same_candidate_own_mesh_count=int((stocksrc==other).sum()),same_current_slope_not_archived=True,eligibility_not_archived=True,default_slope_upper_bound=slope_bound,default_cfg_optimistic_required_tonic_units=math.floor((guard-float(max(gap)))*256/slope_bound)+1,default_cfg_tick_cap_units=768,default_cfg_per_cell_cap_units=1152,default_cfg_conditional_minimum_impossible=True,nominal_panel_status=panel['status'],nominal_zone_outcomes=panel['zone_outcomes'],nominal_choices=choices,remaining_budget=panel['remaining_budget'],remaining_ticks=panel['remaining_ticks'],requested=panel['requested'],physical_authority=False))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(a.raw),indent=2))
