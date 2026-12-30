"""Deterministic independent scan oracle, variable allocation and revision stress.
Synthetic authored independent claims, not native learning or external truth.
"""
import argparse,collections,dataclasses,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
from typed_atlas import *


def sp(raw,s):
 b=s.encode();i=raw.index(b);return Span(i,i+len(b),b)

def make(rng,anchors,i,revision,group):
 a,b=rng.sample(anchors,2);label=f'label-{rng.randrange(8)}';site=rng.choice(('north','south','east'));lo=float(rng.randrange(10));hi=lo+float(rng.randrange(1,4));present=rng.randrange(4)!=0;event_present=rng.randrange(5)!=0
 raw=f'{a.opaque_id} transfer {b.opaque_id} {label} {site} measure {lo:.1f} {hi:.1f}'.encode();sa,sb=sp(raw,a.opaque_id),sp(raw,b.opaque_id)
 observations=(Category(a,'taxonomy',label,present,sp(raw,label)),Parameter(a,'mass','kg',lo,hi,sp(raw,'measure')),Event(f'ev-{i if i<256 else i%128}','transfer',(Role('giver',a,sa),Role('receiver',b,sb)),event_present,sp(raw,'transfer'),(Context('site',site,sp(raw,site)),)))
 return Source(f'source-{i:04d}',revision,group,raw,(IdentityWitness(a,sa),IdentityWitness(b,sb)),observations)

def oracle(records,anchors,h,o):
 cats=collections.defaultdict(list);params=collections.defaultdict(list);events=collections.defaultdict(list);ident=collections.Counter();groups=collections.defaultdict(set)
 for r in records.values():
  for w in r.identities:ident[w.anchor]+=1
  for ob in r.observations:
   if type(ob)is Category:cats[ob.anchor].append((r,ob))
   elif type(ob)is Parameter:params[ob.anchor].append((r,ob))
   else:events[ob.event_id].append((r,ob))
 checks=collections.Counter();statuses=collections.Counter()
 for a in anchors:
  assert len(h.identity_evidence(o,a))==ident[a];checks['identity']+=1
  v=h.category(o,a,'taxonomy');statuses['category:'+v.status]+=1
  ref=collections.defaultdict(lambda:[set(),set()]);n=collections.Counter()
  for r,b in cats[a]:ref[b.label][0 if b.present else 1].add(r.group);n[b.label]+=1
  for label in [f'label-{i}'for i in range(8)]+['unobserved']:
   pos,neg=ref[label];status='conflict'if pos and neg else'observed'if pos else'explicit_absence'if neg else'unknown';observed=v.label(label)
   assert (observed.status,observed.present_groups,observed.absent_groups,len(observed.evidence))==(status,tuple(sorted(pos)),tuple(sorted(neg)),n[label]);checks['category_label']+=1
  pv=h.parameter(o,a,'mass');statuses['parameter:'+pv.status]+=1;pr=params[a]
  if pr:
   l=max(b.low for r,b in pr);u=min(b.high for r,b in pr);assert pv.status==('conflict'if l>u else'observed');assert pv.compatible_interval==(None if l>u else(l,u));assert pv.independent_groups==tuple(sorted({r.group for r,b in pr}));assert len(pv.evidence)==len(pr)
  else:assert pv.status=='unknown'and pv.compatible_interval is None
  checks['parameter']+=1
 # independent current event grouping and edge route: no atlas internal index used.
 event_ref={}
 for eid in [f'ev-{i}'for i in range(256)]+['not-observed']:
  variants=collections.defaultdict(list)
  for r,b in events[eid]:variants[(b.predicate,tuple((x.role,x.anchor.digest)for x in b.roles),tuple((x.axis,x.label)for x in b.contexts),b.present)].append(r)
  st='unknown'if not variants else'conflict'if len(variants)>1 else'observed'if next(iter(variants))[3]else'explicit_absence';event_ref[eid]=(st,variants);observed=h.event(o,eid);statuses['event:'+observed.status]+=1
  assert observed.status==st;got={(v.predicate,tuple((x,a.digest)for x,a in v.roles),v.contexts,v.present):(tuple(sorted(v.groups)),len(v.evidence))for v in observed.variants};assert got=={k:(tuple(sorted({r.group for r in rs})),len(rs))for k,rs in variants.items()};checks['event']+=1
 for a in anchors:
  for f,t in [('giver','receiver'),('receiver','giver')]:
   for site in ('north','south','east','never-observed'):
    context=(('site',site),);ref=set()
    for eid,(st,vs) in event_ref.items():
     for (pred,roles,ctx,present),rs in vs.items():
      role=dict(roles)
      if ctx==context and role[f]==a.digest:ref.add((eid,role[t],ctx,'conflict'if st=='conflict'else'observed'if present else'explicit_absence',tuple(sorted({r.group for r in rs})),len(rs)))
    found=h.edge(o,'transfer',f,a,t,contexts=context);got={(v.event_id,v.target.digest,v.contexts,v.status,v.groups,len(v.evidence))for v in found.candidates};assert got==ref;st='unknown'if not ref else'conflict'if any(x[3]=='conflict'for x in ref)else'observed'if any(x[3]=='observed'for x in ref)else'explicit_absence';assert found.status==st;statuses['edge:'+st]+=1;checks['edge']+=1
 return dict(checks),dict(statuses)

def one(seed):
 rng=random.Random(seed);g=np.random.default_rng(seed);o=Owner(f'property-{seed}');h=Atlas(o,categories=(CategorySpec('taxonomy'),CategorySpec('site')),parameters=(ParameterSpec('mass','float64','kg',0.,100.),),events=(EventSpec('transfer',('giver','receiver'),('site',)),));anchors=[h.mint(o,f'entity-{i:04d}')for i in range(96)];records={};pins={};ids=list(range(384));start=time.monotonic()
 for i in ids:
  r=make(rng,anchors,i,0,f'group-{i%97}');pins[i]=h.register(o,r);records[i]=r
 build=time.monotonic()-start;initial=h.allocation(o);checks,statuses=oracle(records,anchors,h,o);blocks={};widths=(1,2,4,8,16)
 for i,r in records.items():
  ob=r.observations[0]
  if not ob.present:continue
  w=widths[i%len(widths)];x=g.normal(size=w).astype(np.float32);b=h.set_block(o,ob.anchor,'category','taxonomy',pins[i],x);blocks[i]=(ob.anchor,b)
  if len(blocks)==128:break
 before_revisions=h.allocation(o);affected=set(rng.sample(ids,96));revise=set(sorted(affected)[:64]);revoke=affected-revise
 for i in sorted(revise):
  old=pins[i];r=make(rng,anchors,i,1,records[i].group);pins[i]=h.register(o,r,expected_prior=0);records[i]=r;assert not h.current(o,old)
 for i in sorted(revoke):h.revoke(o,pins[i]);assert not h.current(o,pins[i]);del records[i]
 after_revisions=h.allocation(o);expected_stale=0;unchanged=0
 for i,(a,b) in blocks.items():
  v=h.block(o,a,'category','taxonomy',source_id=b.pin.source_id)
  if i in affected:assert v.status=='stale'and v.block is None;expected_stale+=1
  else:assert v.status=='observed'and v.block is b;unchanged+=1
 assert after_revisions['stale_blocks']==expected_stale
 # exact per-source local transform; all other source block bytes/versions stay identical.
 i=next(i for i in blocks if i not in affected and blocks[i][1].width>=2);a,b=blocks[i];n=b.width;M=np.eye(n,dtype=np.float64);M[:2,:2]=[[0.,-1.],[1.,0.]];v=h.transform(o,a,'category','taxonomy',M,expected_version=b.version,source_id=b.pin.source_id);assert v.version==b.version+1;assert np.array_equal(v.vector(),(M@b.vector().astype(float)).astype(np.float32))
 for j,(aa,bb) in blocks.items():
  if j==i or j in affected:continue
  assert h.block(o,aa,'category','taxonomy',source_id=bb.pin.source_id).block is bb
 checks2,statuses2=oracle(records,anchors,h,o);final=h.allocation(o)
 # Negative stale revision must be state neutral, including all sparse counters.
 bad=next(iter(records.values()));before=h.allocation(o)
 try:h.register(o,dataclasses.replace(bad,revision=bad.revision+2),expected_prior=bad.revision)
 except ValueError:pass
 else:raise AssertionError('stale revision admitted')
 assert h.allocation(o)==before;actual=final['coordinates'];dense_same_blocks=len(blocks)*max(widths)
 return dict(seed=seed,initial=initial,allocated_before_revisions=before_revisions,after_revisions=after_revisions,final=final,initial_oracle_checks=checks,initial_status=statuses,final_oracle_checks=checks2,final_status=statuses2,revise=len(revise),revoke=len(revoke),block_unchanged_after_revisions=unchanged,stale_block_count=expected_stale,transformed_source=b.pin.source_id,coordinate_values=actual,uniform_max_width_same_blocks=dense_same_blocks,coordinate_payload_bytes=actual*4,uniform_payload_bytes=dense_same_blocks*4,initial_build_seconds=build,wall_seconds=time.monotonic()-start)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();start=time.monotonic();r=[one(seed)for seed in (4211,4217)];result=dict(status='SYNTHETIC_TYPED_ATLAS_SCAN_ORACLE_PASS',runs=r,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,no_native_claim=True)
 with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
 for q in r:print(q['seed'],q['final_oracle_checks'],q['final_status'],'coordinates',q['coordinate_values'],'vs uniform',q['uniform_max_width_same_blocks'],'exact unaffected',q['block_unchanged_after_revisions'],'stale',q['stale_block_count'])
 print('wall/RSS',result['wall_seconds'],result['peak_rss_kib'])
if __name__=='__main__':main()
