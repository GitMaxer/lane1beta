"""Independent four-zone mid-route actual prefix and residual continuation replay."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,exact_sum,pair,unpair
from experiments.knowledge_core_unification.yellow.y503.audit import inverse
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,pending,choices,propose,events,transition,lazy
from experiments.knowledge_core_unification.yellow.y558.run import safety
def eq(a,b):return digest(a)==digest(b)
def raw(r):return {k:r[k] for k in ('receipt','branch_rows','local_rows','measured_branch')}
def tree(t):
 return SimpleNamespace(**{**{k:torch.from_numpy(unpack(t[k]).copy()) for k in ('w_syn','mask','cascade')},'w_branch_cascade':torch.from_numpy(unpack(t['cascade']).copy()),'d':t['d'],'k':t['k'],'enable_deep_7level':t['enable_deep_7level']})
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,remaining,finish,validate
from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual
from experiments.knowledge_core_unification.yellow.y485.online import pack
def audit_segment(doc,cs,p,mode,v,s):
 trees=doc["trees"]
 assert v['h_unchanged'] and isinstance(v['baseline'],str) and len(v['baseline'])==64
 assert v['start']==[s.next_tick-1]*2 and v['mode']==mode;initial_index=s.index;n=sel=invcount=groups=0;shadows=0;active_sets=set()
 def replay(pre,ss,rr):
  nonlocal invcount
  d=propose(p,s,tuple(pre),tuple(ss),mode);r=rr['receipt'];assert eq(d,r['decision']);f=r['frame'];ev=events(f,s.next_tick,4,p.active_cap);sp=unpack(f['spikes'])
  assert set(f['active'])=={z for z,l in enumerate(rr['local_rows']) if l is not None}
  for z in range(4):
   l=rr['local_rows'][z];br=rr['branch_rows'][z];delivery=r['deliveries'][z];measured=rr['measured_branch'][z]
   if l is not None:assert l['tick']==[s.next_tick]*2 and np.array_equal(unpack(l['native_s']),sp[z]) and np.all(unpack(l['stock_tonic'])==1.5)
   if br is not None:
    assert br['tick']==[s.next_tick]*2 and br['chemistry']['tick']==s.next_tick
    if br.get('refused_current_chemistry'):assert delivery is None and np.any(unpack(d['targets'][z])>0) and not safety(br['chemistry'])[z]
    else:assert delivery is not None and np.array_equal(unpack(br['raw_input']),unpack(delivery['base']))
   if delivery is not None and np.any(unpack(delivery['realized'])>0):
    assert br is not None and safety(br['chemistry'])[z] and l is not None
    try:iv=inverse(trees[z],br)[list(cs[z].actual_branches)]
    except ValueError:assert measured is None and 'readback_refusal' in br
    else:assert measured is not None and np.max(np.abs(iv-np.asarray(measured)))<=1e-12;invcount+=1
   else:assert measured is None
   assert eq(r['readback'][z],measured if ev[z] else None)
  ns,rrr=transition(p,s,d,r['deliveries'],f,r['readback']);assert eq(rrr,r)
  return ns
 for i,r in enumerate(v['records']):
  pre=safety(r['pre_chemistry']);assert list(pre)==r['safe'] and r['pre_chemistry']['tick']==s.next_tick-1
  clock=[s.next_tick-1]*2
  assert r['group_verified']==dict(sha=r['pre_sha'],weight=doc['weight'],rng=r['pre_rng'],clock=clock,snapshot_sha=r['snapshot_sha'],source_unchanged=True,same_life=True);groups+=1
  def check(c):
   nonlocal n
   st=c['restored'];assert st==dict(snapshot_sha=r['snapshot_sha'],rng=r['pre_rng'],clock=clock,same_life=True) and c['physical_authority'] is False
   rr=c['raw'];ns=replay(pre,c['subset'],rr);assert digest(rr)==c['sha'];mass=sum((unpair(d['mass']) for d in rr['receipt']['deliveries'] if d is not None),F(0));assert mass==unpair(c['cost_branch'])
   assert c['status']==('qualified' if all(rr['receipt']['qualified'][z] for z in c['subset']) else 'refused');n+=1
   return c
  shadow=check(r['shadow']);shadows+=1;assert shadow['subset']==[] and not any(shadow['raw']['receipt']['qualified']) and unpair(shadow['cost_branch'])==0
  active=tuple(shadow['raw']['receipt']['frame']['active']);active_sets.add(active)
  sp=[x for x in choices(p,s,pre) if set(x['subset'])<=set(active)];cand={tuple(c['subset']):c for c in r['candidates']}
  def ec(x):
   c=check(cand[x['subset']]);assert tuple(c['raw']['receipt']['frame']['active'])==active;return c
  chosen,proof=lazy(sp,ec);assert eq(proof,r['lazy']) and (chosen['subset'] if chosen else None)==r['selected'] and set(map(tuple,proof['tested']))==set(cand)
  rr=raw(r);assert digest(rr)==(chosen or shadow)['sha'] and tuple(rr['receipt']['frame']['active'])==active;sel+=1
  s=replay(pre,tuple(r['selected'] or ()),rr)

 assert s.index-initial_index==v['route_ticks']==len(v['records']) and n==v['preview_ticks'] and s.chain==v['chain'] and list(s.spent)==v['spent'] and list(s.cursor)==v['cursor']
 if v['terminal'] is not None:assert eq(pending(p,s),v['terminal']) and v['terminal']['terminal']
 else:assert s.status==v['status']
 return s,dict(committed=s.index-initial_index,speculative=n,shadow=shadows,selected_exact=sel,inverse_checks=invcount,groups=groups,active_sets=[list(a) for a in sorted(active_sets)])
def audit(path):
 b=path.read_bytes();doc=json.loads(b);assert doc['status']=='complete' and doc['seed'] in (28351,28353,28357)
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'))
 assert doc['source']==name and doc['source_pin']==q.packet.source_pin and doc['h_sha']==q.packet.h_sha and q.width==512
 tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);assert caps==tuple(doc['capacities']) and len(doc['warmup'])==8
 g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt)
 assert eq(asdict(g),doc['geometry']) and eq(asdict(p),doc['plan'])
 out=dict(seed=seed,status='complete',raw_sha=hashlib.sha256(b).hexdigest(),source=name,h_sha=q.packet.h_sha,training_ticks=doc['training_ticks'],warmup_ticks=8,arms={});tc=doc['training_ticks']+8;ts=0;prefix_signatures=[];root_pins=[]
 for label in ('unperturbed','frozen','remap','sham'):
  a=doc['arms'][label];s=start(p,doc['rest_clock'][0]);l=begin(q,m,doc['rest_clock'][0],p.budget,p.scale);rs=[];prefix_native=[];ct=st=inv=0
  for v in a['prefix']['steps']:
   s,x=audit_segment(doc,cs,p,'correct',v,s);ct+=x['committed'];st+=x['speculative'];inv+=x['inverse_checks'];rs.extend(r['receipt'] for r in v['records']);prefix_native.extend(raw(r) for r in v['records'])
  prefix_signatures.append((digest(prefix_native),a['prefix']['end_rng'],a['prefix']['end_clock'],a['prefix']['end_sha']))
  assert a['prefix']['end_clock']==[s.next_tick-1]*2 and ct==len(rs)<=4
  o=dict(status=a['status'],prefix_ticks=ct,prefix_speculative=st,prefix_inverse_checks=inv);out['arms'][label]=o
  tc+=ct;ts+=st
  if not rs:assert a['status']=='prefix_no_ticks';continue
  ll=append_epoch(q,m,l,g,p,rs);vv,seen=validate(q,m,ll)
  assert eq(asdict(ll),a['prefix']['ledger']) and int(seen.sum())==a['prefix']['observed'];o['prefix_observed']=int(seen.sum())
  pending_mask=(q.packet.h()>0)&~seen
  if not seen.any() or not pending_mask.any() or s.status!='running':
   assert a['status']=='prefix_admission_refused';continue
  # The first eligible acquisition boundary is deterministic and not selected
  # from later outcomes. No prefix row after first nonempty evidence.
  if len(rs)>1:
   _,previous=validate(q,m,append_epoch(q,m,l,g,p,rs[:-1]));assert not previous.any()
  block=min(g.facet_zone[i] for i in np.flatnonzero(pending_mask.any(axis=1)))
  root=a['root'];ch=root['chemistry'];assert root['blocked']==block and root['clock']==a['prefix']['end_clock'] and root['rng']==a['prefix']['end_rng']
  if label=='unperturbed':assert all(safety(ch)) and root['sha']==a['prefix']['end_sha'];base_ch=ch
  else:
   assert tuple(i!=block for i in range(4))==safety(ch) and ch['atp'][block]==.20 and ch['ado'][block]==.80
   for k in ('tick','global_ado','phase'):assert ch[k]==base_ch[k]
   for k in ('atp','ado'):assert all(ch[k][z]==base_ch[k][z] for z in range(4) if z!=block)
   root_pins.append((root['sha'],root['rng'],root['clock'],digest(ch)))
  if label in ('unperturbed','frozen'):gg,cc,pp=g,cs,p
  else:
   rr=remaining(q,m,ll,caps,safety(ch))
   if rr['status']!='mapped_residual':assert a['status']==rr['status'];continue
   gg=rr['geometry']
   try:cc,pp=build_residual(q,m,ll,gg,tt)
   except ValueError:assert a['status']=='remaining_dose_refusal';continue
   s=start(pp,ll.next_tick-1)
  assert eq(asdict(gg),a['geometry']) and eq(asdict(pp),a['plan'])
  v=a['continuation'];assert v['mode']==('sham' if label=='sham' else 'correct')
  if v['records']:assert v['records'][0]['pre_chemistry']==ch and v['start']==root['clock'] and v['baseline']==root['sha']
  end,x=audit_segment(doc,cc,pp,v['mode'],v,s);tc+=x['committed'];ts+=x['speculative'];o.update(continuation=x)
  future=[r['receipt'] for r in v['records']]
  if label in ('unperturbed','frozen'):
   ll2=append_epoch(q,m,l,g,p,rs+future);values,obs=validate(q,m,ll2);spent=ll2.spent
  elif label=='remap':
   ll2=append_epoch(q,m,ll,gg,pp,future) if future else ll;values,obs=validate(q,m,ll2);spent=ll2.spent
  else:
   values=vv.copy();obs=seen.copy();pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(gg.facet_zone,gg.facet_offset,strict=True)) for k in range(4)}
   for ar in future:
    for z,j in enumerate(ar['decision']['batches']):
     if j is None or not ar['qualified'][z]:continue
     bb=pp.batches[z][j]
     for po,kb in zip(bb.positions,bb.branches,strict=True):
      i,k=pos[z,po];assert not obs[i,k];values[i,k]=ar['readback'][z][kb]/pp.scale;obs[i,k]=True
   spent=pair(unpair(ll.spent)+unpair(end.spent))
  assert np.array_equal(values[seen],vv[seen]) and a['old_prefix_exact'] and F(*spent)<=F(*l.budget) and eq(spent,a['spent']) and end.next_tick-l.start_tick-1==a['ticks']<=l.max_ticks
  err=float(np.max(abs(values-q.packet.h())));ok=np.array_equal(obs,q.packet.h()>0) and err<=1e-4
  assert a['max_error']==err and a['observed']==int(obs.sum()) and a['required']==int((q.packet.h()>0).sum()) and a['status']==('qualified_support_assisted' if ok else 'refused')
  o.update(old_prefix_exact=True,observed=a['observed'],required=a['required'],error=err,ticks=a['ticks'],spent=a['spent'],blocked=block)
 assert len(set(map(digest,prefix_signatures)))==1
 if root_pins:assert len(set(map(digest,root_pins)))==1 and len(root_pins)==3
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];out.update(committed=tc,speculative=ts,matched_prefix=True,matched_challenge_root=bool(root_pins));return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
