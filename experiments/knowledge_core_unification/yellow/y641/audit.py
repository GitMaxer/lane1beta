"""Independent actual residual source seam audit, no model weight reads."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose as geometry
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,events
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y563.audit import tree,audit_segment
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance as custody_advance
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair,unpack
from experiments.knowledge_core_unification.yellow.y596.run import prior_exact,old_current_exact
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y611.prior import proposal_panel,verify_binding
from experiments.knowledge_core_unification.yellow.y611.qualification import stock_stage,qualify,TICK_CAP,TOTAL_CAP
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.yellow.y641.policy import seal,choose,original,eligible,trigger_ok
from experiments.knowledge_core_unification.yellow.y641.continuation import PHASES
from experiments.knowledge_core_unification.yellow.y641.run import SEEDS,ORDERS,compare,verify_common
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y557.plan import transition

def eq(a,b):return digest(a)==digest(b)
def live_local_summary(stock,stage,z,cfg):
 cfg=cfg[z];need(cfg['zone']==z and cfg['dt']>0 and cfg['c_m']>0 and cfg['g_d']>0 and len(cfg['cfg_sha'])==64,'actual current live local config pin');r=stock['raw']['stock_rows'][z]
 if r is None or r['pre'] is None:
  l=stock['raw']['local_rows'][z];need(not stage['admitted_to_exact_preview'] and (not stage['branch']['all_exact'] or l.get('comparator_refusal')), 'missing comparator may only accompany explicit numeric/actual comparator refusal');return dict(zone=z,actual_comparator_present=False,local_status=stage['status'],native_reason=stock['raw']['receipt']['reason'][z],comparator_refusal=l.get('comparator_refusal'),admitted=False,live_cfg=cfg,actual_inverse_error=stage['branch']['rows'][0]['actual_inverse_error'])
 pre=r['pre'];gap=unpack(pre['gap']);slope=unpack(pre['slope']);eligible=unpack(pre['eligible']);mask=unpack(pre['stock']);need(np.all(slope[eligible] <= cfg['dt']/cfg['c_m']+1e-6),'actual local measured positive slope bounded by exact current dt/Cm');a=stage['prepared']['joint']['local'][z];return dict(zone=z,actual_comparator_present=True,gap_min=float(np.min(gap)),gap_max=float(np.max(gap)),max_eligible_slope=float(np.max(slope[eligible],initial=0)),eligible_count=int(eligible.sum()),stock_spike_count=int(mask.sum()),local_status=a['status'],local_reason=a['reason'],exact_minimum_units=a['cost_units'],admitted=stage['admitted_to_exact_preview'],input_sha=pre['input_sha'],pool_sha=pre['pool_sha'],live_cfg=cfg,actual_inverse_error=stage['branch']['rows'][0]['actual_inverse_error'])
def audit_journal(path,doc):
 p=path.with_name(f"{doc['seed']}.journal.jsonl");data=p.read_bytes();actual=[json.loads(line) for line in data.splitlines()];expected=[]
 def seg(mode,scope,rows):
  for i,r in enumerate(rows):
   for c in [r['shadow'],*r['candidates']]:expected.append(dict(mode=mode,scope=scope,row=dict(index=i,candidate=c,pre_sha=r['pre_sha'],pre_rng=r['pre_rng'],snapshot_sha=r['snapshot_sha'])))
   expected.append(dict(mode=mode,scope=scope,row=dict(index=i,committed=r)))
 for mode in doc['arm_order']:
  a=doc['arms'][mode]
  if mode=='stock':seg(mode,'stock',a['segment']['records']);continue
  seg(mode,'adaptive_prefix',a['prefix']['records']);tr=a['trigger']
  if tr is not None:
   i=tr['prefix_committed'];cur=tr['current']
   for c in [tr['shadow'],*tr['candidates']]:expected.append(dict(mode=mode,scope='adaptive_prefix',row=dict(index=i,candidate=c,pre_sha=cur['owner_sha'],pre_rng=cur['rng'],snapshot_sha=cur['root_sha'])))
   expected.append(dict(mode=mode,scope='adaptive_prefix',row=dict(index=i,trigger=tr)))
  for r in a['records']:
   expected.append(dict(mode=mode,scope='adaptive_current',row=dict(phase='shadow',receipt=r['shadow'])))
   if 'original' in r:expected.append(dict(mode=mode,scope='adaptive_current',row=dict(phase='stock_probe',receipt=r['original']['stock'])))
   if 'stock_probe' in r:expected.append(dict(mode=mode,scope='adaptive_current',row=dict(phase='stock_probe',receipt=r['stock_probe'])))
   if 'active_preview' in r:expected.append(dict(mode=mode,scope='adaptive_current',row=dict(phase='active_preview',receipt=r['active_preview'])))
 need(len(actual)==len(expected) and all(eq(a,b) for a,b in zip(actual,expected,strict=True)),'independent exact native append-only journal chronology');return dict(journal_sha=sha256(data).hexdigest(),journal_exact_rows=len(actual))
def audit(path):
 data=path.read_bytes();doc=json.loads(data);seed=doc['seed'];need(seed in SEEDS,'predeclared fresh owner');o=dict(seed=seed,status=doc['status'],raw_sha=sha256(data).hexdigest(),physical_ticks=doc['physical_ticks'],preview_ticks=doc['preview_ticks'],training_ticks=doc['training_ticks'],warmup_ticks=doc['warmup_ticks'],physical_authority=False,energy_authority=False)
 if doc['status']!='complete_paired_attempt':o.update(engineering_partial_unverified=True,error=doc.get('error'));return o
 need(doc['training_ticks']==20 and doc['warmup_ticks']==8 and len(doc['warmup'])==8 and tuple(doc['arm_order'])==ORDERS[seed],'actual fixed prep and arm order');w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));need(q.packet.source_pin==doc['source_pin'] and q.packet.h_sha==doc['h_sha'] and name==doc['source'],'same typed exact source/h');tt=[tree(t) for t in doc['trees']];g=geometry(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(doc['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);need(eq(asdict(g),doc['geometry']) and eq(asdict(p0),doc['plan']) and p0.budget==p0.nominal,'same one original nominal budget');base=doc['arms']['stock'];ad=doc['arms']['adaptive'];need(base['owner_rollback_exact'] and ad['owner_rollback_exact'] and eq(base['initial_scope'],ad['initial_scope']),'ordinary full exact root rollback/common initial owner');l0=begin(q,m,base['segment']['start'][0],p0.budget,p0.scale);s0=start(p0,l0.start_tick);need(eq(asdict(l0),base['initial_ledger']) and eq(asdict(l0),ad['initial_ledger']),'same original ledger');_,au=audit_segment(dict(trees=doc['trees'],weight=doc['weight']),cc0,p0,'correct',base['segment'],s0);need(eq(au,base['audit']) and au['committed']==base['counts']['committed'] and au['speculative']==base['counts']['preview'],'independent stock full original actual controls');ll=append_epoch(q,m,l0,g,p0,[r['receipt'] for r in base['segment']['records']]) if base['segment']['records'] else l0;v,seen=validate(q,m,ll);need(eq(asdict(ll),base['final_ledger']) and int(seen.sum())==base['observed'] and float(np.max(abs(v-q.packet.h())))==base['max_error'],'actual stock measured full ledger');o.update(stock_observed=int(seen.sum()),stock_error=base['max_error'],stock_actual_parity=au['selected_exact'],stock_inverse_checks=au['inverse_checks']);pre=ad['prefix'];s,pa=audit_segment(dict(trees=doc['trees'],weight=doc['weight']),cc0,p0,'correct',pre,s0);need(eq(pa,ad['prefix_audit']) and pa['committed']==ad['prefix_counts']['committed'],'exact actual adaptive common prefix');l=append_epoch(q,m,l0,g,p0,[r['receipt'] for r in pre['records']]) if pre['records'] else l0;v0,seen0=validate(q,m,l);need(eq(asdict(l),ad['prefix_ledger']),'exact old captured factual prefix');o['prefix_actual_parity']=pa['selected_exact'];o['prefix_inverse_checks']=pa['inverse_checks'];common=verify_common(base,ad);need(eq(common,doc['common']),'actual same-root common prefix/refusal');o['common']=common;trigger=ad['trigger'];expected_spec=pa['speculative']+(1+len(trigger['candidates']) if trigger else 0);need(expected_spec==ad['prefix_counts']['preview'],'actual legacy trigger previews counted even no selected legacy commit');ss=s0;rows=[]
 # Independent causal first-trigger replay, not outcome selection: no prior
 # actual prefix row was eligible under the fixed rule.
 for r in pre['records']:
  if sum(len(bs)-ss.cursor[z] for z,bs in enumerate(p0.batches))==1:
   led=append_epoch(q,m,l0,g,p0,rows) if rows else l0;fa=eligible(q,m,led)
   if fa is not None:need(not trigger_ok(p0,ss,g,fa,object() if r['selected'] is not None else None,r['candidates']),'earlier actual whole facet trigger silently skipped')
  ss,_=transition(p0,ss,r['receipt']['decision'],r['receipt']['deliveries'],r['receipt']['frame'],r['receipt']['readback']);rows.append(r['receipt'])
 if trigger is None:
  need(not ad['records'] and ad['tonic_units']==0 and eq(ad['final_ledger'],base['final_ledger']) and ad['route_ticks']==base['route_ticks'],'actual independently repeated stock no-op only');o.update(adaptive_observed=ad['observed'],adaptive_error=ad['max_error'],adaptive_branch=ad['final_ledger']['spent'],actual_tonic_units=0,actual_selected_parity=0,actual_inverse_checks=0,actual_local_checks=0,actual_old_prefix_bitwise=True,whole_facet_real_commits=0,complete_field=ad['status']=='qualified_complete_field');
 else:
  need(trigger['pending_facet']==eligible(q,m,l) and trigger_ok(p0,s,g,trigger['pending_facet'],None,trigger['candidates']) and eq(trigger['prior_ledger'],asdict(l)),'first predeclared current exact whole-facet event refusal');cur=trigger['current'];need(cur['clock']==[l.next_tick-1]*2 and cur['weight']==doc['weight'] and cur['h_sha']==doc['h_sha'],'same current actual trigger source/root');o.update(trigger_tick=l.next_tick,prior_measured=int(seen0.sum()),original_zone=trigger['original_zone']);p,cc,mp=p0,cc0,dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);spent=0;cnt={k:0 for k in PHASES};inv=loc=0;last=cur['resource'];qualified=0
  for row in ad['records']:
   if row['status']!='actual_selected_and_custody_exact':o['engineering_partial_unverified']=True;break
   c=row['current'];need(eq(c['resource'],last) and c['weight']==doc['weight'] and c['h_sha']==doc['h_sha'] and c['clock']==[l.next_tick-1]*2 and row['tick']==l.next_tick and row['tonic_before']==spent,'same previous actual resource/clock/source weight');safe=tuple(row['safe']);need(safety(c['resource'])==safe,'current physical safety');bound=suffix(q,m,l,tt,p,s,cc,mp);panel=proposal_panel(q,m,l,tt,safe);nom=seal(panel,c);need(eq(bound,row['bound']) and eq(panel,row['panel']) and eq(nom,row['nomination']),'prior pure whole residual panel and sealed choices before shadow');sh=row['shadow'];f=sh['raw']['receipt']['frame'];route=tuple(f['active']);ev=events(f,l.next_tick,4,2);need(sh['sha']==digest(sh['raw']) and eq(sh['restored'],dict(root_sha=c['root_sha'],rng=c['rng'],clock=c['clock'],resource_sha=c['resource']['sha'],same_life=True)) and row['route']==list(route) and row['stock_event']==list(ev),'actual stock shadow scope/route/events/rollback');_,i,j=replay(sh['raw'],p,s,cc,doc['trees'],sh['scope'],c['resource']);inv+=i;loc+=j;cnt['shadow']+=1;first=l.next_tick==trigger['current']['clock'][0]+1
   if first:
    need(eq(c,trigger['current']) and old_current_exact(sh['raw'],trigger['shadow']['raw']) and eq(panel,trigger['nominal_panel']) and eq(nom,trigger['nomination']),'same causal presealed actual current trigger shadow');ori=row['original'];oz=trigger['original_zone'];n0=original(nom,oz);need(eq(n0,ori['nomination']) and old_current_exact(ori['stock']['raw'],trigger['candidates'][0]['raw']),'same current original stock event refusal');st0=stock_stage(n0,ori['stock'],c,p,s,cc,doc['trees'],safe,route,spent);need(eq(st0,ori['stage']) and st0['branch']['all_exact'] and ori['original_tonic_not_tested'],'original actual stock comparator diagnostic, no tonic intervention');cnt['stock_probe']+=1;inv+=st0['actual_stock_inverse_checks'];loc+=st0['actual_local_checks'];o['original_same_current_local']=live_local_summary(ori['stock'],st0,oz,row['live_config'])
   child=choose(nom,list(route),list(ev),first,trigger['original_zone']);need(eq(child,row['selected_nominee']),'current shadow only observed alternative policy');candidate=sh;chosen=(p,s,cc,mp,bound);pr0=None;sub=()
   if child is not None:
    z=child['selected']['zone'];
    if first:need(z!=trigger['original_zone'],'actual presealed alternative differs from original')
    try:built,pp,ps,bnd=verify_binding(q,m,l,tt,safe,route,c,panel,child)
    except ValueError as ex:need(str(ex)==row['binding_refusal'],'exact structural refusal')
    else:
     codes,mapping=built['codecs'],built['mapping'];need(eq(asdict(pp),row['alternate_plan']) and eq(mapping,row['alternate_mapping']) and eq(bnd,row['alternate_suffix']) and built['sha']==row['built_sha'],'same whole residual exact alternate structure');stock=row['stock_probe'];stage=stock_stage(child,stock,c,pp,ps,codes,doc['trees'],safe,route,spent);need(eq(stage,row['stage']),'exact same-current alternate branch/comparator stock stage');cnt['stock_probe']+=1;active=row.get('active_preview');cand,pf=qualify(child,stock,stage,active,c,pp,ps,codes,doc['trees'],safe,route,spent);need(eq(pf,row['proof']),'exact actual alternate preview qualification');cnt['active_preview']+=int(active is not None);inv+=pf['actual_branch_inverse_checks'];loc+=pf['actual_local_checks']
     if first:o['alternate_same_current_local']=live_local_summary(stock,stage,z,row['live_config'])
     if pf['qualified']:candidate=cand;chosen=(pp,ps,codes,mapping,bnd);pr0=stage['prepared'] if pf['execution_kind']=='joint' else None;sub=(z,)
   pp,ps,codes,mapping,bnd=chosen;actual=row['actual'];need(row['selected_subset']==list(sub) and row['selected_preview_sha']==candidate['sha']==digest(actual),'separately executed selected exact actual native raw parity');ns0,i,j=replay(actual,pp,ps,codes,doc['trees'],actual['resource']['scope'],c['resource'],prepared=pr0,probe=bool(sub and pr0 is None));inv+=i;loc+=j;cnt['committed']+=1;last=actual['resource']['post'];u=actual['actual_tonic_units'];need(type(u) is int and 0<=u<=TICK_CAP and spent+u<=TOTAL_CAP and (bool(sub) or u==0),'strict actual cumulative dose');spent+=u;after,ns,cu=custody_advance(q,m,l,tt,pp,ps,codes,mapping,actual['receipt'],row['actual_scope'],c['owner_sha'],c['root_sha'],route,safe,bnd);need(ns==ns0 and eq(cu,row['custody']) and eq(asdict(after),row['post_ledger']) and eq(asdict(ns),row['post_state']),'actual immutable full custody replay');need((cu['full_requested'] and cu['actual_added_count']==panel['requested_coordinates'] and cu['actual_added_sha']==panel['requested_facts_sha'] and F(*cu['actual_spent'])*2**22==child['selected']['current_mass_units']) if sub else (cu['actual_added_count']==0 and F(*cu['actual_spent'])==0),'actual full original fact or no drive');qualified+=int(bool(sub));
   if sub:o['qualified_current_event']=dict(tick=row['tick'],zone=sub[0],stock_spikes=int(np.sum(unpack(stock['raw']['receipt']['frame']['spikes'])[sub[0]])),actual_spikes=int(np.sum(unpack(actual['receipt']['frame']['spikes'])[sub[0]])),stock_own_mesh_count=int(np.sum(unpack(stock['raw']['receipt']['frame']['source'])==sub[0])),actual_own_mesh_count=int(np.sum(unpack(actual['receipt']['frame']['source'])==sub[0])),same_action_tonic_comparator=bool(pr0 is not None and actual['joint_local_group']['verified']),actual_branch_q22=int(F(*cu['actual_spent'])*2**22),actual_tonic_q8=u,actual_chemistry_pre=dict(phase=c['resource']['phase'],atp=c['resource']['atp'][sub[0]],ado=c['resource']['ado'][sub[0]],global_ado=c['resource']['global_ado']),actual_chemistry_post=dict(phase=actual['resource']['post']['phase'],atp=actual['resource']['post']['atp'][sub[0]],ado=actual['resource']['post']['ado'][sub[0]],global_ado=actual['resource']['post']['global_ado']),actual_local_call_chemistry=actual['local_rows'][sub[0]]['chemistry'])
   l,p,s,cc,mp=after,pp,ns,codes,mapping
  if o.get('engineering_partial_unverified'):return o
  v,seen=validate(q,m,l);need(eq(asdict(l),ad['final_ledger']) and np.all(seen[seen0]) and v[seen0].tobytes()==v0[seen0].tobytes() and ad['old_prefix_bitwise'] and cnt==ad['counts'] and spent==ad['tonic_units'] and ad['owner_rollback_exact'],'final exact actual old prefix, clock/dose/current parity and owner rollback');ok=bool(np.array_equal(seen,q.packet.h()>0) and np.max(abs(v-q.packet.h()))<=1e-4);need(ok==(ad['status']=='qualified_complete_field') and int(seen.sum())==ad['observed'] and float(np.max(abs(v-q.packet.h())))==ad['max_error'],'actual complete or explicit horizon refusal');o.update(alternate_observed=int(seen.sum()),alternate_error=ad['max_error'],alternate_branch=l.spent,nominal_global_branch_budget=l.budget,absolute_elapsed_ticks=l.next_tick-l.start_tick-1,actual_tonic_units=spent,actual_selected_parity=cnt['committed'],actual_inverse_checks=inv,actual_local_checks=loc,actual_old_prefix_bitwise=True,whole_facet_real_commits=qualified,complete_field=ok,physical_authority=False)
 cp=compare(base,ad);need(eq(cp,doc['comparison']),'same strict whole route improvement/no-regression gate');o['comparison']=cp;need(doc['physical_ticks']==28+base['counts']['committed']+ad['prefix_counts']['committed']+ad['counts']['committed'] and doc['preview_ticks']==base['counts']['preview']+ad['prefix_counts']['preview']+sum(ad['counts'][k] for k in PHASES[:-1]),'exact all native computations including trigger previews');o.update(audit_journal(path,doc));return o
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(a.raw),indent=2))
