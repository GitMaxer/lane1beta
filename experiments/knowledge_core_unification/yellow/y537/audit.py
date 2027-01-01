"""Independent actual action-conditioned labels and compute prior replay.
No model sees current specimen label before prediction. Native physical
receipts and source field checked independently from raw actual archived data.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from experiments.knowledge_core_unification.yellow.y522.audit import tree_pin,inverse
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.yellow.y459.capture import fixture
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,begin,propose,deliver,transition,unpack,digest,event_pair
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y501.tonic import verify,after_local,admit_current,BASE
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select
from experiments.knowledge_core_unification.yellow.y509.budget import verify as verify_budget
from experiments.knowledge_core_unification.yellow.y537.compute_prior import FIT,CAL,HELD,Model,feature,begin as prior_begin,predict as prior_predict,observe as prior_observe
def req(v,m):
 if not v:raise ValueError(m)
def eq(a,b):return digest(a)==digest(b)
class CarrierPolicy:
 identity=sha256(b'Y537 current exact active branch preview; learned compute-only prior, fixed native qualification').hexdigest()
 def predict(self,row):
  v=row['pre']['safe'];return dict(status='fixed_carrier' if v else 'chemical_refusal',score=1. if v else 0.,accepted=v)
def audit(path,seal=None):
 raw=path.read_bytes();doc=json.loads(raw);seed=doc['seed'];cohort='fit' if seed in FIT else 'cal' if seed in CAL else 'held';req(seed in FIT+CAL+HELD and doc['cohort']==cohort,'explicit prospective owner cohort')
 result=dict(owner=seed,cohort=cohort,status=doc['status'],archive_sha=sha256(raw).hexdigest(),physical_ticks=doc['physical_ticks'],preview_ticks=doc['preview_ticks'],admitted=doc['status']=='complete',episodes=[],summary=[])
 if not result['admitted']:req(doc['status'].endswith('refused') and not doc['attempts'] and not doc['preview_ticks'],'explicit pre-carrier FIT refusal');return result
 models={}
 if cohort=='held':
  req(seal is not None and doc['seal_sha']==sha256(seal.read_bytes()).hexdigest(),'exact pre-held model seal')
  for k,v in json.loads(seal.read_bytes())['models'].items():
   if v['selected'] is not None:models[k]=Model(**v['selected']['model'])
 else:req(seal is None and doc['seal_sha'] is None,'no seal or held labels in FIT/CAL capture')
 pol=CarrierPolicy();req(doc['policy_pins']['fixed']==pol.identity,'fixed physical branch policy')
 cs=tuple(SimpleNamespace(**c) for c in doc['codecs']);trees=doc['trees']
 for c,t in zip(cs,trees):
  req(tree_pin(t)==t['tree_sha']==c.tree_sha,'actual tree weight/map pin');req(digest([c.positions,c.actual_branches,c.electrodes,c.gains,c.width,c.physical_k,c.k,c.tree_sha])==c.map_sha,'actual sparse map SHA');w=unpack(t['w_syn']);m=unpack(t['mask']);req(all(int(m[e])==b and float(w[b,e])==g for b,e,g in zip(c.actual_branches,c.electrodes,c.gains)),'existing native positive electrode gains')
 w,m,sources,_,_=fixture(seed);committed=spec=0;offset_baselines={}
 req(len(doc['attempts'])==2 and [a['source_name'] for a in doc['attempts']]==[x['id'] for x in sources],'all declared current source attempts')
 for a in doc['attempts']:
  packet=QualifiedPacket.issue(m,(*HOME,'sense','agent',a['source_name'],'patient')).validate(m);h=packet.h().reshape(2,128);req(packet.h_sha==a['field_sha'] and packet.source_pin==a['source_pin'],'exact current HKB source field pin')
  bp=make_plan(h,cs,packet_pin=packet.source_pin,policy_pin=pol.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);req(eq(asdict(bp),a['plans']['fixed']),'fixed current branch target plan')
  for name,arm in a['arms'].items():
   mode=arm['mode'];capture=mode=='capture_stock';prior_mode='always' if mode in ('capture_stock','capture_route') else mode;model=models.get(mode);st=prior_begin();state=begin(bp,arm['route_start'][0]);spent=0;rows=[];hist=list(doc['rest_history']);clock=doc['D_clock'][0];nprev=ngroup=nsel=0;nlabels=npositive=nchanged=0;v=np.zeros((2,128));seen=np.zeros((2,128),bool)
   req(arm['start']==doc['D_clock'] and arm['h_unchanged'] and arm['offset']==len(arm['prelude']) and arm['route_start']==[clock+arm['offset']]*2,'exact prelude/source scope')
   key=arm['offset'];first=arm['records'][0] if arm['records'] else None;bp0=dict(baseline=arm['baseline'],prelude=arm['prelude'],first_sha=first['pre_sha'] if first else None,first_rng=first['pre_rng'] if first else None)
   if key in offset_baselines:req(eq(bp0,offset_baselines[key]),'exact same-owner neutral prelude and current offset baseline across arms/sources')
   else:offset_baselines[key]=bp0
   for f in arm['prelude']:
    clock+=1;hist.append(list(event_pair(f,clock)))
   for i,r in enumerate(arm['records']):
    tick=state.next_tick;pre=r['phys_pre'];req(pre['clock']==[tick-1]*2 and pre['history']==hist[-8:] and pre['slot']==i%8,'exact before-clock and actual previous committed history')
    # Recreate low-dimensional pre features and pending geometry from current plan.
    geom=[]
    for z in range(2):
     j=state.cursor[z];remain=len(bp.batches[z])-j;b=bp.batches[z][j] if remain else None;geom.append(dict(pending=b is not None,mass=float(Fraction(*b.mass)) if b else 0.,count=len(b.positions) if b else 0,remaining=remain,cursor=j,qmax=float(np.max(unpack(b.correct))) if b else 0.))
    req(eq(geom,r['geom']),'exact before-pending geometry')
    feature(pre,geom,'phys')
    pp=r['pre'];safe=pre['phase']=='awake' and min(x[0] for x in pre['chem'])>=.25 and max(max(x[1],x[3]) for x in pre['chem'])<=.75
    req(all(p['safe']==safe and p['zone']==z and p['chem']['tick']==tick-1 and p['chem']['atp']==[x[0] for x in pre['chem']] and p['chem']['ado']==[x[1] for x in pre['chem']] and p['chem']['global_ado']==pre['chem'][0][3] and p['chem']['phase']==pre['phase'] for z,p in enumerate(pp)),'pre-only chemistry gate')
    eligible=tuple(z for z in range(2) if pp[z]['safe'] and state.cursor[z]<len(bp.batches[z]))
    def choice(ss):return propose(bp,state,pol,[dict(p,safe=p['safe'] and z in ss) for z,p in enumerate(pp)],tick=tick,mode='correct')
    specs=[]
    for ss in ((0,1),(0,),(1,)):
     if not set(ss)<=set(eligible) or tuple(z for z,b in enumerate(choice(ss)['batches']) if b is not None)!=ss:continue
     mass=sum((Fraction(*bp.batches[z][state.cursor[z]].mass) for z in ss),Fraction());specs.append(dict(subset=ss,mass=(mass.numerator,mass.denominator)))
    pd=prior_predict(model,st,pre,geom,bool(specs),prior_mode);req(eq(pd,r['prior_decision']),'before-current compute prior exact replay')
    def raw_receipt(raw,decision):
     rec=raw['receipt'];req(eq(decision,rec['decision']),'before-current physical subset');req(list(event_pair(rec['frame'],tick))==rec['events'],'actual current spike+Mesh')
     charges=[]
     for z,b in enumerate(decision['batches']):
      d=rec['deliveries'][z];l=raw['local_rows'][z];br=raw['branch_rows'][z];measured=raw['measured_branch'][z]
      if d is not None:
       req(br is not None and br['tick']==[tick,tick] and np.array_equal(unpack(br['raw_input']),unpack(d['base'])) and eq(deliver(decision['targets'][z],unpack(d['base']),adjust=allocate),d),'current native exact FP32 branch base/dose')
      if l is not None and l['plan'] is not None:
       tp=l['plan'];verify(tp);req(tp['chem']==l['actual_chem'] and tp['tick']==tick and tp['zone']==z and np.all(unpack(l['inputs']['args'][3])==BASE),'actual local current comparator scope');u=unpack(l['actual_tonic_arg']).reshape(-1).astype('f4');s=unpack(l['native_s']).reshape(-1)>0;g=unpack(l['native_v_s_pre_reset']).reshape(-1).astype('f4')-unpack(l['native_theta_eff']).reshape(-1).astype('f4');loc=after_local(tp,u,s,g);req(eq(loc,l['after']),'actual local output and tonic charge');charges.append((tp['spent_before_units'],loc['actual_extra_units']))
      if d is not None and np.any(unpack(d['realized'])>0):
       try:
        inv=inverse(trees[z],br)[list(cs[z].actual_branches)];req(measured is not None and np.max(abs(inv-np.asarray(measured)))<=1e-12,'independent actual tree inverse')
       except ValueError:req('readback_refusal' in br and measured is None,'explicit branch refusal')
       if l is not None and l['plan'] is not None:
        expected=(unpack(d['realized'])[list(cs[z].electrodes)].astype('f8')*np.asarray(cs[z].gains)).tolist();qual=admit_current(l['plan'],l['after'],rec['frame'],branch_observed=measured,branch_expected=expected,branch_tol=bp.branch_tol);req(eq(qual,raw['local_admission'][z]) and eq(rec['readback'][z],measured if qual['status']=='current_event_branch_qualified' else None),'actual current physical admission')
     cost=spent
     for before,units in sorted(charges):req(before==cost,'actual local cumulative budget call order');cost+=units
     ns,replay=transition(bp,state,decision,rec['deliveries'],rec['frame'],rec['readback']);req(eq(replay,rec) and cost==raw['tonic_spent_units'],'physical route and tonic current receipt');return ns,cost
    chosen=None
    if pd['attempt']:
     n=len(r['candidates']);ngroup+=1
     req(eq(r['group_scope'],dict(native_snapshot_contract='integrated.native_tick_snapshot.v2',no_external_callback=True,quiescent_credit=True,root_per_candidate_count=n,full_per_candidate_count=0,intermediate_full_scope='not_fully_observed' if n else 'verified',full_group_boundary=True,physical_authority=False)),'explicit dual preview scope, no physical authority')
     g=r['group_verified'];req(eq(g,dict(sha=r['pre_sha'],weight=doc['frozen_weight_sha'],rng=r['pre_rng'],clock=[tick-1]*2,snapshot_sha=r['snapshot_sha'],source_unchanged=True,same_life=True)),'full group before any actual commit')
     it=iter(r['candidates'])
     def preview(spec):
      nonlocal nprev
      c=next(it);req(tuple(c['subset'])==spec['subset'],'actual deterministic candidate enumeration');raw=c['raw'];ns,cost=raw_receipt(raw,choice(c['subset']));qualified=all(raw['receipt']['qualified'][z] for z in c['subset']) and not raw['fatal'];req(c['sha']==digest(raw) and c['status']==('qualified' if qualified else 'refused') and c['cost_tonic']==cost-spent,'actual action-qualified label')
      mass=sum((Fraction(*u['mass']) for u in raw['receipt']['deliveries'] if u is not None),Fraction());req(mass==Fraction(*c['cost_branch']),'exact actual candidate mass')
      req(eq(c['preview_scope'],dict(status='dual_preview_only',native_snapshot_contract='integrated.native_tick_snapshot.v2',physical_authority=False)),'candidate preview is not physical authority');rr=c['restored'];req(eq(rr,dict(snapshot_sha=r['snapshot_sha'],rng=r['pre_rng'],clock=[tick-1]*2,same_life=True,sha=None,weight=None)),'dual root rollback exact and no fabricated intermediate full');nprev+=1;return c
     chosen,receipt=lazy_select(specs,preview);req(eq(receipt,r['lazy']) and next(it,None) is None,'exact lazy candidate proof')
     label=chosen is not None;nlabels+=1;npositive+=label
    else:
     label=None;req(not r['candidates'] and r['group_verified'] is None and r['lazy'] is None and r['snapshot_sha'] is None,'skipped current action cannot imply observed label')
    req(r['preview_label'] is label and r['preview_winner']==(chosen['subset'] if chosen else None),'exact current label/unknown')
    selected=chosen['subset'] if chosen and not capture else None;req(r['selected']==selected,'actual committed choice; no-dose capture cannot acquire')
    actual={k:r[k] for k in ('receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal')}
    if selected is not None:req(digest(actual)==chosen['sha'],'selected actual raw physical parity');nsel+=1
    state,spent=raw_receipt(actual,choice(selected or ()));req(not r['fatal'],'actual tonic safety')
    st,upd=prior_observe(model,st,pd,label);req(eq(st,r['prior_state']) and eq(upd,r['prior_update']),'causal compute-only online state; no update on unknown');nchanged+=upd['updated'];hist.append(list(event_pair(r['receipt']['frame'],tick)))
    for z,b in enumerate(r['receipt']['decision']['batches']):
     if r['receipt']['qualified'][z]:
      ba=bp.batches[z][b]
      for pos,j in zip(ba.positions,ba.branches,strict=True):req(not seen[z,pos],'unique actual observed support');v[z,pos]=r['receipt']['readback'][z][j]/bp.scale;seen[z,pos]=True
    rows.append(dict(pre=pre,geom=geom,label=label))
   er=float(np.max(abs(v-h)));ok=bool(not capture and state.status=='support_complete' and np.array_equal(seen,h>0) and er<=1e-4);f=arm['field']
   req(f['max_error']==er and f['status']==('qualified_support_assisted' if ok else 'refused') and f['observed_positive']==int(seen.sum()) and f['required_positive']==int((h>0).sum()) and ((ok and np.array_equal(v,np.asarray(f['values']))) or (not ok and f['values'] is None)),'exact reconstructed actual field')
   req(state.index==arm['route_ticks'] and state.chain==arm['chain'] and spent==arm['tonic_spent_units'] and nprev==arm['preview_ticks'] and eq(st,arm['prior_final']),'exact route and compute state terminal')
   if capture:req(state.index==32 and state.cursor==(0,0) and Fraction(*state.spent)==0 and not ok,'stock-only label capture cannot deliver')
   elif arm['terminal'] is not None:req(verify_budget(arm['terminal']),'exact terminal fixed-budget proof')
   else:req(state.status==arm['status'],'actual terminal state')
   req(arm['physical_ticks']==state.index+arm['offset'],'prelude+route physical count')
   committed+=arm['physical_ticks'];spec+=nprev
   result['episodes'].append(dict(source=a['source'],mode=mode,offset=arm['offset'],rows=rows))
   result['summary'].append(dict(source=a['source'],mode=mode,offset=arm['offset'],field=ok,field_error=er,committed=arm['physical_ticks'],route=state.index,speculative=nprev,group_boundaries=ngroup,selected=nsel,labels=nlabels,positive=npositive,online_state_changes=nchanged,full_arm_wall_sec=arm['full_arm_wall_seconds']))
 req(committed==doc['carrier_committed'] and spec==doc['preview_ticks'] and doc['physical_ticks']==committed+sum(x['ticks'] for x in doc['training'])+sum(x['report']['physical_ticks'] for x in doc['fit'].values()),'all committed/speculative native counts')
 result['rows']=[r for ep in result['episodes'] for r in ep['rows']];return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seal',type=Path);a=p.parse_args();d=audit(a.archive,a.seal);a.out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));print(d['owner'],d['status'],len(d.get('rows',[])),d['physical_ticks'],d['preview_ticks'])
