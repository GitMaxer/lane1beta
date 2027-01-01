"""Independent native stock prior audit. Compare all actual/skipped receipts;
a deferred action is unknown unless separately observed at identical root
in the fixed independent baseline arm. Never grants physical authority.
"""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y459.capture import fixture
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,begin,digest
from experiments.knowledge_core_unification.yellow.y509.budget import verify as verify_budget
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select
from experiments.knowledge_core_unification.yellow.y533.run import CarrierPolicy
from experiments.knowledge_core_unification.yellow.y503.audit import tree_pin
from experiments.knowledge_core_unification.yellow.y544.archive import positive
from experiments.knowledge_core_unification.yellow.y545.audit import spec,replay,raw,eq
from experiments.knowledge_core_unification.yellow.y551.prior import defer
S=((0,1),(0,),(1,))

def audit(path):
 b=path.read_bytes();doc=json.loads(b);out=dict(seed=doc['seed'],status=doc['status'],archive_sha=hashlib.sha256(b).hexdigest(),committed=doc['physical_ticks'],speculative=doc['preview_ticks'],sources=[])
 if doc['status']!='complete':return out
 seed=doc['seed'];_,m,sources,_,_=fixture(seed);trees=doc['trees'];g=[positive(t) for t in trees];total_c=total_s=0
 cs=[SimpleNamespace(**c) for c in doc['codecs']];common=min(map(len,g))
 for z,(c,t) in enumerate(zip(cs,trees,strict=True)):
  assert tree_pin(t)==c.tree_sha==t['tree_sha'] and c.k==common
  actual=tuple(sorted(sorted(g[z],key=lambda z:(-z[2],z[0]))[:c.k]))
  assert list(zip(c.actual_branches,c.electrodes,c.gains))==list(actual)
  assert digest([c.positions,c.actual_branches,c.electrodes,c.gains,c.width,c.physical_k,c.k,c.tree_sha])==c.map_sha
 for a,src in zip(doc['attempts'],sources,strict=True):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',src['id'],'patient'));packet=q.validate(m);h=packet.h().reshape(2,128);assert packet.h_sha==a['field_sha'] and packet.source_pin==a['source_pin']
  p=make_plan(h,cs,packet_pin=packet.source_pin,policy_pin=CarrierPolicy().identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);assert eq(asdict(p),a['plans']['fixed'])
  o=dict(source=a['source'],arms={});out['sources'].append(o);baselines=set()
  for name,v in a['arms'].items():
   isprior=name=='prior';assert v['h_unchanged'] and v['guard']=='dual' and v['prior']==isprior and v['mode']=='preview_stock';baselines.add(v['baseline']);s=begin(p,v['start'][0]);spent=0;n=sel=invcount=deferrals=forced=0;values=np.zeros((2,128),float);seen=np.zeros((2,128),bool)
   for i,r in enumerate(v['records']):
    clock=[s.next_tick-1]*2;gg=r['group_verified'];assert gg==dict(sha=r['pre_sha'],weight=doc['frozen_weight_sha'],rng=r['pre_rng'],clock=clock,snapshot_sha=r['snapshot_sha'],source_unchanged=True,same_life=True)
    sc=r['group_scope'];assert sc['no_external_callback'] and sc['quiescent_credit'] and not sc['physical_authority'] and sc['full_group_boundary'] and sc['full_per_candidate_count']==0 and sc['root_per_candidate_count']==len(r['candidates'])
    candidates={tuple(c['subset']):c for c in r['candidates']};specs=[]
    for ss in S:
     if all(r['pre'][z]['safe'] and s.cursor[z]<len(p.batches[z]) for z in ss) and tuple(z for z,b in enumerate(spec(p,s,r['pre'],ss,'correct')['batches']) if b is not None)==ss:
      mass=sum((F(*p.batches[z][s.cursor[z]].mass) for z in ss),F(0));specs.append(dict(subset=ss,mass=(mass.numerator,mass.denominator)))
    joint=candidates[(0,1)] if isprior and any(x['subset']==(0,1) for x in specs) else None
    deferred=tuple(z for z in defer(joint,i) if any(x['subset']==(z,) for x in specs)) if isprior else ()
    gate=dict(enabled=isprior,scope='empirical_joint_shadow_deferral_no_authority',index=i,periodic_fallback=i%3==2,joint_sha=joint['sha'] if joint is not None else None,deferred=list(deferred),physical_authority=False)
    assert r['lazy']['compute_prior']==gate and all((z,) not in candidates for z in deferred)
    deferrals+=len(deferred);forced+=bool(isprior and i%3==2 and joint is not None)
    use=[x for x in specs if x['subset'] not in [(z,) for z in deferred]]
    def evalc(x):
     nonlocal n,invcount
     c=candidates[x['subset']];st=c['restored'];assert st['snapshot_sha']==r['snapshot_sha'] and st['rng']==r['pre_rng'] and st['clock']==clock and st['same_life'] and st['sha'] is None and st['weight'] is None
     assert not c['preview_scope']['physical_authority']
     rr=c['raw'];ns,ic=replay(p,s,r['pre'],tuple(c['subset']),'correct',rr,trees,cs,spent);assert digest(rr)==c['sha'];invcount+=ic;n+=1
     assert c['status']==('qualified' if all(rr['receipt']['qualified'][z] for z in c['subset']) and not rr['fatal'] else 'refused')
     mass=sum((F(*x['mass']) for x in rr['receipt']['deliveries'] if x is not None),F(0));assert F(*c['cost_branch'])==mass and c['cost_tonic']==rr['tonic_spent_units']-spent
     return c
    chosen,proof=lazy_select(use,evalc);assert eq(proof,{k:v for k,v in r['lazy'].items() if k!='compute_prior'}) and set(map(tuple,proof['tested']))==set(candidates) and (chosen['subset'] if chosen else None)==r['selected']
    rr=raw(r)
    if chosen:assert digest(rr)==chosen['sha'];sel+=1
    s,ic=replay(p,s,r['pre'],tuple(r['selected'] or ()), 'correct',rr,trees,cs,spent);invcount+=ic;spent=rr['tonic_spent_units']
    for z,b in enumerate(rr['receipt']['decision']['batches']):
     if b is None or not rr['receipt']['qualified'][z]:continue
     ba=p.batches[z][b]
     for pos,j in zip(ba.positions,ba.branches,strict=True):assert not seen[z,pos];values[z,pos]=rr['receipt']['readback'][z][j]/p.scale;seen[z,pos]=True
   assert s.index==v['route_ticks']==len(v['records']) and n==v['preview_ticks'] and s.chain==v['chain'] and list(s.spent)==v['spent']
   if v['terminal'] is not None:assert verify_budget(v['terminal']) and v['terminal']['status']=='terminal_budget_refusal'
   else:assert s.status==v['status']
   err=float(np.max(abs(values-h)));qualified=bool(s.status=='support_complete' and np.array_equal(seen,h>0) and err<=1e-4);f=v['field'];assert f['status']==('qualified_support_assisted' if qualified else 'refused') and f['max_error']==err and f['observed_positive']==int(seen.sum()) and (np.array_equal(values,np.asarray(f['values'])) if qualified else f['values'] is None)
   o['arms'][name]=dict(committed=s.index,speculative=n,selected_exact=sel,inverse_checks=invcount,field=f['status'],error=err,spent=v['spent'],tonic=spent,wall=v['full_arm_wall_seconds'],deferred=deferrals,periodic=forced)
   total_c+=s.index;total_s+=n
  assert len(baselines)==1
  # The paired baseline provides independently observed status ONLY for the
  # identical actual current root and subset. Divergent roots remain unknown.
  comp=dict(same_root=0,same_actual=0,observed_refused=0,observed_qualified=0,unknown=0,selected_diff=0)
  rr=a['arms']['baseline']['records'];ss=a['arms']['prior']['records']
  for i,sr in enumerate(ss):
   dr=sr['lazy']['compute_prior']['deferred'];r=rr[i] if i<len(rr) else None
   match=bool(r is not None and all(r[k]==sr[k] for k in ('pre_sha','pre_rng','snapshot_sha','pre')))
   if match:
    comp['same_root']+=1;comp['same_actual']+=eq(raw(r),raw(sr));comp['selected_diff']+=r['selected']!=sr['selected']
   ix={tuple(c['subset']):c for c in r['candidates']} if match else {}
   for z in dr:
    c=ix.get((z,));comp['observed_refused' if c and c['status']=='refused' else 'observed_qualified' if c and c['status']=='qualified' else 'unknown']+=1
  assert comp['observed_refused']+comp['observed_qualified']+comp['unknown']==o['arms']['prior']['deferred'];o['paired']=comp
 assert total_c==doc['carrier_committed'] and total_s==doc['preview_ticks']
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
