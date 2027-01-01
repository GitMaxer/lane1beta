"""Independent actual four-zone native source/map/current-root/branch replay."""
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
def audit(path):
 b=path.read_bytes();doc=json.loads(b);assert doc['status']=='complete';seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);trees=doc['trees'];tt=[tree(t) for t in trees];caps=tuple(len(valid(t)) for t in tt)
 assert tuple(doc['capacities'])==caps and doc['top_k']==2 and doc['training_ticks']>=0 and len(doc['warmup'])==8
 out=dict(seed=seed,status='complete',raw_sha=hashlib.sha256(b).hexdigest(),committed=doc['physical_ticks'],speculative=doc['preview_ticks'],training_ticks=doc['training_ticks'],warmup_ticks=8,capacities=caps,sources=[]);tc=doc['training_ticks']+8;ts=0
 for a,name in zip(doc['sources'],sorted(w.states)[:2],strict=True):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert a['source']==name and a['source_pin']==q.packet.source_pin and a['h_sha']==q.packet.h_sha and q.width==512
  if a['status']=='geometry_refused':
   try:g=choose(q.packet.h()>0,caps,safety(a['initial_chemistry']),active_cap=2);build(q,m,g,tt)
   except ValueError:pass
   else:raise ValueError('unreproduced geometry refusal')
   out['sources'].append(dict(source=name,status=a['status']));continue
  g=choose(q.packet.h()>0,caps,safety(a['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt)
  assert eq(asdict(g),a['g']) and eq(asdict(p),a['plan']) and eq([asdict(c) if c else None for c in cs],a['codecs'])
  x=bind(q,m,g);o=dict(source=name,status='mapped',h_sha=q.packet.h_sha,g_sha=g.identity,demand=g.demand,lower_ticks=g.lower_ticks,required=int((x>0).sum()),arms={});out['sources'].append(o)
  for mode,v in a['arms'].items():
   assert v['h_unchanged'] and isinstance(v['baseline'],str) and len(v['baseline'])==64
   s=start(p,v['start'][0]);assert v['start']==doc['rest_clock'];n=sel=invcount=groups=0;values=np.zeros_like(x);seen=np.zeros(x.shape,bool);ez=set();shadows=0;active_sets=set()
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
    assert r['group_verified']==dict(sha=r['pre_sha'],weight=doc['frozen_weight_sha'],rng=r['pre_rng'],clock=clock,snapshot_sha=r['snapshot_sha'],source_unchanged=True,same_life=True);groups+=1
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
    for z,j in enumerate(rr['receipt']['decision']['batches']):
     if j is None or not rr['receipt']['qualified'][z]:continue
     ba=p.batches[z][j];ez.add(z)
     for pos,k in zip(ba.positions,ba.branches,strict=True):assert not seen[z,pos];values[z,pos]=rr['receipt']['readback'][z][k]/p.scale;seen[z,pos]=True
   assert s.index==v['route_ticks']==len(v['records']) and n==v['preview_ticks'] and s.chain==v['chain'] and list(s.spent)==v['spent'] and list(s.cursor)==v['cursor']
   if v['terminal'] is not None:assert eq(pending(p,s),v['terminal']) and v['terminal']['terminal']
   else:assert s.status==v['status']
   err=float(np.max(abs(values-x)));qualified=bool(s.status=='support_complete' and np.array_equal(seen,x>0) and err<=1e-4);f=v['field'];assert f['status']==('qualified_support_assisted' if qualified else 'refused') and f['max_error']==err and f['observed']==int(seen.sum()) and (np.array_equal(values,np.asarray(f['values'])) if qualified else f['values'] is None)
   if qualified:assert inverse_numeric(q,m,g,values,seen)['status']=='detached_numeric_only'
   o['arms'][mode]=dict(committed=s.index,speculative=n,shadow=shadows,selected_exact=sel,inverse_checks=invcount,groups=groups,field=f['status'],max_error=err,observed=f['observed'],required=f['required'],evidence_zones=sorted(ez),active_sets=[list(a) for a in sorted(active_sets)],mass=v['spent'],baseline=v['baseline']);tc+=s.index;ts+=n
  c=a['stock_control'];assert c['scope']=='actual_neutral_stock_no_branch_control' and c['physical_ticks']==a['arms']['correct']['route_ticks'] and c['start']==doc['rest_clock'] and [f['tick'] for f in c['frames']]==list(range(c['start'][0]+1,c['start'][0]+c['physical_ticks']+1))
  assert len({v['baseline'] for v in a['arms'].values()})==1
  o['stock_control']=dict(ticks=c['physical_ticks'],own_events=sum(sum(events(f,f['tick'],4,2)) for f in c['frames']),field_authority=False);tc+=c['physical_ticks']
  u,v=o['arms']['correct'],o['arms']['sham'];o['paired']=dict(same_start=u['baseline']==v['baseline'],same_mass=F(*u['mass'])==F(*v['mass']),same_window=u['committed']==v['committed'])
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks']
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
