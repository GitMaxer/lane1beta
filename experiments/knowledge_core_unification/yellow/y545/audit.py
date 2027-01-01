"""Independent actual source/geometry/transaction/native branch replay."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y459.capture import fixture
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,begin,propose,transition,unpack,digest
from experiments.knowledge_core_unification.yellow.y501.tonic import verify,after_local,admit_current
from experiments.knowledge_core_unification.yellow.y509.budget import verify as verify_budget
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select
from experiments.knowledge_core_unification.yellow.y533.run import CarrierPolicy,compare
from experiments.knowledge_core_unification.yellow.y503.audit import tree_pin,inverse
from experiments.knowledge_core_unification.yellow.y544.archive import positive,dct
from experiments.knowledge_core_unification.yellow.y544.geometry import frontier
S=((0,1),(0,),(1,))
def eq(a,b):return digest(a)==digest(b)
def spec(p,s,pre,ss,mode):
 pp=[dict(v,safe=v['safe'] and z in ss) for z,v in enumerate(pre)]
 return propose(p,s,CarrierPolicy(),pp,tick=s.next_tick,mode=mode)
def native_order(rec,raw):
 # Native MoE executes active_ids in physical route order, not numeric zone
 # order; shared tonic spend must be replayed in that exact event-frame order.
 active=tuple(rec['frame']['active']);assert len(set(active))==len(active) and all(type(z) is int and z in (0,1) for z in active)
 inactive=tuple(z for z in range(2) if z not in active)
 assert all(raw['local_rows'][z] is None and raw['branch_rows'][z] is None for z in inactive)
 return active+inactive
def replay(p,s,pre,ss,mode,raw,trees,cs,spent0):
 d=spec(p,s,pre,ss,mode);assert eq(d,raw['receipt']['decision'])
 rec=raw['receipt'];count=0;spent=spent0
 for z in native_order(rec,raw):
  b=raw['branch_rows'][z];delivery=rec['deliveries'][z];local=raw['local_rows'][z];read=raw['measured_branch'][z]
  if b is not None:assert delivery is not None and b['tick']==[s.next_tick]*2 and np.array_equal(unpack(b['raw_input']),unpack(delivery['base']))
  if local is not None and local['plan'] is not None:
   tp=local['plan'];assert verify(tp) and tp['chem']==local['actual_chem'] and tp['spent_before_units']==spent
   u=unpack(local['actual_tonic_arg']).reshape(-1).astype('f4');v=unpack(local['native_s']).reshape(-1)>0;g=unpack(local['native_v_s_pre_reset']).reshape(-1)-unpack(local['native_theta_eff']).reshape(-1)
   af=after_local(tp,u,v,g);assert eq(af,local['after']);spent+=af['actual_extra_units']
  if delivery is not None and np.any(unpack(delivery['realized'])>0):
   try:inv=inverse(trees[z],b)[list(cs[z].actual_branches)]
   except ValueError:assert read is None and 'readback_refusal' in b
   else:assert read is not None and np.max(np.abs(inv-np.asarray(read)))<=1e-12;count+=1
   if local is not None and local['plan'] is not None:
    expected=(unpack(delivery['realized'])[list(cs[z].electrodes)].astype('f8')*np.asarray(cs[z].gains)).tolist();qual=admit_current(local['plan'],local['after'],rec['frame'],branch_observed=read,branch_expected=expected,branch_tol=p.branch_tol)
    assert eq(qual,raw['local_admission'][z]) and eq(rec['readback'][z],read if qual['status']=='current_event_branch_qualified' else None)
 assert spent==raw['tonic_spent_units']
 ns,rr=transition(p,s,d,rec['deliveries'],rec['frame'],rec['readback']);assert eq(rr,rec)
 return ns,count
def raw(r):return {k:r[k] for k in ('receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal')}
def audit(path):
 b=path.read_bytes();doc=json.loads(b);out=dict(seed=doc['seed'],status=doc['status'],archive_sha=hashlib.sha256(b).hexdigest(),committed=doc['physical_ticks'],speculative=doc['preview_ticks'],sources=[])
 if doc['status']!='complete':return out
 seed=doc['seed'];_,m,sources,_,_=fixture(seed);trees=doc['trees'];g=[positive(t) for t in trees];total_c=total_s=0
 for a,src in zip(doc['attempts'],sources,strict=True):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',src['id'],'patient'));packet=q.validate(m);h=packet.h().reshape(2,128);assert packet.h_sha==a['field_sha'] and packet.source_pin==a['source_pin'] and np.all(h<=1)
  support=tuple(int(x) for x in (h>0).sum(axis=1));geo=frontier(g,support);assert tuple(a['support'])==support and all(eq(dct(geo[k]),a['geometry'][k]) for k in a['geometry'])
  row=dict(source=a['source'],support=support,geometry=a['geometry'],representations={})
  baselines=set()
  for name,rep in a['representations'].items():
   cs=[SimpleNamespace(**c) for c in rep['codecs']];widths=geo['baseline' if name=='common' else 'precision_noninferior'].widths
   for z,(c,t) in enumerate(zip(cs,trees,strict=True)):
    assert tree_pin(t)==c.tree_sha==t['tree_sha'] and c.k==widths[z]
    actual=tuple(sorted(sorted(g[z],key=lambda z:(-z[2],z[0]))[:c.k]))
    assert list(zip(c.actual_branches,c.electrodes,c.gains))==list(actual)
    assert digest([c.positions,c.actual_branches,c.electrodes,c.gains,c.width,c.physical_k,c.k,c.tree_sha])==c.map_sha
   p=make_plan(h,cs,packet_pin=packet.source_pin,policy_pin=CarrierPolicy().identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);assert eq(asdict(p),rep['plan'])
   o=dict(widths=widths,scale=p.scale,nominal=p.nominal,arms={});row['representations'][name]=o
   for mode,v in rep['arms'].items():
    assert v['h_unchanged'] and v['guard']=='dual';baselines.add(v['baseline']);s=begin(p,v['start'][0]);branchmode='sham' if mode=='preview_reverse' else 'correct';spent=0;n=sel=invcount=0;values=np.zeros((2,128),float);seen=np.zeros((2,128),bool)
    for r in v['records']:
     clock=[s.next_tick-1]*2;gg=r['group_verified'];assert gg==dict(sha=r['pre_sha'],weight=doc['frozen_weight_sha'],rng=r['pre_rng'],clock=clock,snapshot_sha=r['snapshot_sha'],source_unchanged=True,same_life=True)
     sc=r['group_scope'];assert sc['no_external_callback'] and sc['quiescent_credit'] and not sc['physical_authority'] and sc['full_group_boundary'] and sc['full_per_candidate_count']==0 and sc['root_per_candidate_count']==len(r['candidates'])
     candidates={tuple(c['subset']):c for c in r['candidates']};specs=[]
     for ss in S:
      if all(r['pre'][z]['safe'] and s.cursor[z]<len(p.batches[z]) for z in ss) and tuple(z for z,b in enumerate(spec(p,s,r['pre'],ss,branchmode)['batches']) if b is not None)==ss:
       mass=sum((F(*p.batches[z][s.cursor[z]].mass) for z in ss),F(0));specs.append(dict(subset=ss,mass=(mass.numerator,mass.denominator)))
     def evalc(x):
      nonlocal n,invcount
      c=candidates[x['subset']];st=c['restored'];assert st['snapshot_sha']==r['snapshot_sha'] and st['rng']==r['pre_rng'] and st['clock']==clock and st['same_life'] and st['sha'] is None and st['weight'] is None
      assert not c['preview_scope']['physical_authority']
      rr=c['raw'];ns,ic=replay(p,s,r['pre'],tuple(c['subset']),branchmode,rr,trees,cs,spent);assert digest(rr)==c['sha'];invcount+=ic;n+=1
      assert c['status']==('qualified' if all(rr['receipt']['qualified'][z] for z in c['subset']) and not rr['fatal'] else 'refused')
      mass=sum((F(*x['mass']) for x in rr['receipt']['deliveries'] if x is not None),F(0));assert F(*c['cost_branch'])==mass and c['cost_tonic']==rr['tonic_spent_units']-spent
      return c
     chosen,proof=lazy_select(specs,evalc);assert eq(proof,r['lazy']) and (chosen['subset'] if chosen else None)==r['selected']
     rr=raw(r)
     if chosen:assert digest(rr)==chosen['sha'];sel+=1
     s,ic=replay(p,s,r['pre'],tuple(r['selected'] or ()),branchmode,rr,trees,cs,spent);invcount+=ic;spent=rr['tonic_spent_units']
     rec=rr['receipt']
     for z,b in enumerate(rec['decision']['batches']):
      if b is None or not rec['qualified'][z]:continue
      ba=p.batches[z][b]
      for pos,j in zip(ba.positions,ba.branches,strict=True):assert not seen[z,pos];values[z,pos]=rec['readback'][z][j]/p.scale;seen[z,pos]=True
    assert s.index==v['route_ticks']==len(v['records']) and n==v['preview_ticks'] and s.chain==v['chain'] and list(s.spent)==v['spent']
    if v['terminal'] is not None:assert verify_budget(v['terminal']) and v['terminal']['status']=='terminal_budget_refusal'
    else:assert s.status==v['status']
    err=float(np.max(abs(values-h)));qualified=bool(s.status=='support_complete' and np.array_equal(seen,h>0) and err<=1e-4);f=v['field'];assert f['status']==('qualified_support_assisted' if qualified else 'refused') and f['max_error']==err and f['observed_positive']==int(seen.sum()) and (np.array_equal(values,np.asarray(f['values'])) if qualified else f['values'] is None)
    if mode=='preview_reverse':assert not qualified or err<=1e-4
    o['arms'][mode]=dict(committed=s.index,speculative=n,selected_exact=sel,inverse_checks=invcount,field=f['status'],error=err,spent=v['spent'],tonic=spent,wall=v['full_arm_wall_seconds'])
    total_c+=s.index;total_s+=n
   assert eq(compare(rep['arms']['preview_active'],rep['arms']['preview_reverse']),rep['strict_reverse'])
  assert len(baselines)==1;out['sources'].append(row)
 assert total_c==doc['carrier_committed'] and total_s==doc['preview_ticks']
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
