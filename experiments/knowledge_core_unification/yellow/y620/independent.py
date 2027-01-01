"""Independent Y620 live-fence, route and current canonical carrier audit.
Read-only archive diagnostics: never issue a live receipt or reconstruct owner.
No weights loaded here; separate Y620 full-vocab audit owns actual score replay.
"""
import argparse,json,collections,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture,swap_values
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y620.audit_carrier import audit_four
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y563.audit import tree
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y620.evaluate import strict_reverse
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate

MODES_FIT=('carrier_lexical','measured');MODES_HELD=('carrier_lexical','measured','mask_only','amplitude_swap','neutral');MODES_SHAM=('sham',)
def require(v,msg):
 if not v:raise ValueError(msg)
def eq(a,b):return digest(a)==digest(b)
def pin(x):return isinstance(x,str) and len(x)==64 and all(v in '0123456789abcdef' for v in x)

def geometry_check(r,q,m,bp=None):
 """Independent current source and detached map reconstruction, no authority.
 Also ensure every nonempty current departure has the initial chemistry root.
 """
 p0=q.validate(m);tt=[tree(t) for t in r['trees']];g=choose(p0.h()>0,tuple(len(valid(t)) for t in tt),safety(r['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.)
 require(eq(asdict(g),r['geometry']) and eq(asdict(p),r['plan']),'current detached geometry and exact physical plan differ')
 if bp is not None:require(eq(bp,r['plan']),'actual carrier plan differs from predeclared FIT plan')
 require(r['source_pin']==p0.source_pin and r['h_sha']==p0.h_sha and r['typed_receipt']['generation']==q.generation,'current exact source/gen pins')
 require(r['typed_receipt']['plan_sha']==p.identity and all(pin(r[k]) for k in ('baseline','baseline_rng','post_owner_sha','post_rng','post_weight','physical_digest')),'current actual owner/root/plan pins')
 if 'current_map_guard' in r:
  require(eq(r['current_map_guard'],dict(live_verify=True,independent_tree_rebuild=True,geometry_sha=g.identity,plan_sha=p.identity)),'live current map guard receipt mismatch')
  if r['typed_receipt']['status']=='qualified_online_support':require(eq(r.get('same_generation_stale_rng_negative'),dict(refused=True,zero_native_ticks=True,owner_rng_clock_restored=True)),'same-generation stale live RNG negative absent/failed')
  else:require('same_generation_stale_rng_negative' not in r,'nonfactual control misreported live factual negative')
 if r['segment']['records']:
  first=r['segment']['records'][0];require(eq(first['pre_chemistry'],r['initial_chemistry']) and first['pre_rng']==r['baseline_rng'],'first actual chemistry/RNG differs from initial live capture')
  # Native source-free stimulus preparation may change BPE caches; do not
  # demand unsupported whole-owner SHA equality across that preparation.
 return g,p

def diagnostic_sham(r,q,m,g,p):
 """Reconstruct sham numeric diagnostics ONLY from actually qualified local
 physical branch readback, not factual ledger and never an online receipt.
 Independent audit_four already verified every native branch/event receipt.
 """
 h=q.validate(m).h();v=np.zeros_like(h);seen=np.zeros(h.shape,bool);mapping={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(g.facet_zone,g.facet_offset,strict=True)) for k in range(4)};changed=0;selected_batches=0
 for row in r['segment']['records']:
  a=row['receipt']
  for z,j in enumerate(a['decision']['batches']):
   if j is None or not a['qualified'][z]:continue
   b=p.batches[z][j];selected_batches+=1;changed+=int(not np.array_equal(unpack(b.correct),unpack(b.sham)))
   for pos,kb in zip(b.positions,b.branches,strict=True):
    i,k=mapping[z,pos];require(not seen[i,k] and h[i,k]>0,'duplicate sham diagnostic support');v[i,k]=a['readback'][z][kb]/p.scale;seen[i,k]=True
 return dict(observed=int(seen.sum()),required=int((h>0).sum()),numeric_error=float(np.max(abs(v-h))),full_support=bool(np.array_equal(seen,h>0)),changed_selected_batches=changed,selected_batches=selected_batches,factual_authority=False)

def panel_check(a,q,m,expected_cases,fit,modes,chart_sha,bridge_sha,partition_sha):
 r=a['physical'];f=r['live_fence'];p=q.validate(m);rece=r['typed_receipt'];panel=a['panel']
 if panel is None:
  require(a['status']!='complete','complete readout without panel')
  return dict(panel_present=False,rows=0,modes=0,reason=a['reason'])
 require(a['status']=='complete' and r['live_fence_post_exact'] is True and eq([panel['state'],panel['rng'],panel['clock']],[f['owner'],f['rng'],f['clock']]),'panel not rooted in same actual live post-carrier fence')
 require(eq(panel['rows'] and [x['case'] for x in panel['rows']],expected_cases),'case identity/order or FIT/held panel differs from preregistration')
 require(rece['status']=='qualified_online_support' if modes!=MODES_SHAM else rece['status']=='refused','physical current qualification or sham diagnostic scope')
 counts=collections.Counter();stock_matches=0;stock_comparisons=0
 for row,case in zip(panel['rows'],expected_cases,strict=True):
  require(tuple(row['arms'])==modes,'missing, extra or reordered declared control arm');ref=None
  for mode,a in row['arms'].items():
   rd=a['read'];route=a['route'];meta=route['meta'];require(rd['owner_sha']==panel['state'] and rd['fit'] is fit and rd['rollback_exact'] is True,'native read not same live root or FIT/held scope')
   _rows(rd);require(len(rd['report']['rows'])==1 and rd['report']['rows'][0]['case_id']==case['id'],'native read case not predeclared')
   require(route['mode']==mode,'route mode mismatch');stock=unpack(route['stock_pole']);actual=unpack(route['actual_pole']);require(stock.shape==actual.shape==(64,) and np.isfinite(stock).all() and np.isfinite(actual).all(),'invalid native context pole shape/finite')
   if mode=='carrier_lexical':
    require(meta is not None and meta['status']=='source_chart' and eq(meta['address'],q.address) and meta['source_pin']==p.source_pin and meta['map_sha']==chart_sha and meta['partition_sha']==partition_sha and meta['source_span_ids'] and pin(meta['lexical_sha']) and pin(meta['context_sha']),'carrier lexical typed source/chart receipt mismatch');ref=route['stock_pole']
   elif mode=='sham':require(meta is None and np.array_equal(stock,actual),'reverse sham promoted to physical chart or altered stock pole')
   else:
    require(ref is not None and meta is not None and meta['scope']=='support_assisted' and meta['control']==mode and meta['source_pin']==p.source_pin and meta['field_sha']==p.h_sha and meta['bridge_sha']==bridge_sha and meta['chart_sha']==chart_sha and meta['receipt_sha']==rece['native_sha'] and meta['field_error']==rece['max_error'],'measured/control not bound to current actual typed live receipt')
    stock_comparisons+=1;stock_matches+=int(eq(route['stock_pole'],ref))
    lat=np.asarray(meta['actual_source_latent']);require(lat.ndim==1 and lat.size>0 and np.isfinite(lat).all(),'invalid represented chart latent')
    if mode=='amplitude_swap':
     require(meta['status']=='counterfactual_amplitude_swap','amplitude control marked factual')
     v=np.frombuffer(bytes.fromhex(rece['values']),'<f8');require(abs(float(np.linalg.norm(swap_values(v)-v))-meta['swap_field_l2'])<=1e-12 and meta['swap_field_l2']>0,'wrong or degenerate actual amplitude involution')
    else:require(meta['status']=='typed_physical_bridge' and meta['physical_positive']==rece['observed'] and meta['declared_structural_zeros']==rece['declared_structural_zeros'] and 0<=meta['context_delta']<=1e-6,'physical support/context scope mismatch')
   counts['modes']+=1;counts[mode]+=1;counts['complete_with_eos']+=int(rd['report']['rows'][0]['completed_correct'] and rd['report']['rows'][0]['learned_eos'])
 return dict(panel_present=True,rows=len(panel['rows']),modes=counts['modes'],mode_counts={k:counts[k] for k in modes},full_native_correct_eos=counts['complete_with_eos'],same_stock_context_receipts=stock_matches,stock_context_comparisons=stock_comparisons)

def journal_counts(path,journal):
 out=collections.defaultdict(collections.Counter)
 if not path.exists():return out
 for line in path.open():
  x=json.loads(line);idx=x['attempt'] if journal else -1;r=x['row'] if journal else x
  out[idx]['committed']+=int('committed' in r);out[idx]['preview']+=int('candidate' in r)
 return out

def audit(path):
 data=path.read_bytes();x=json.loads(data);seed=x['seed'];body,m,states,src,fits,held=fixture(seed);out=dict(seed=seed,status=x['status'],raw_sha=sha256(data).hexdigest(),scope='detached independent actual live fence/map/route receipt audit, no current authority and no weight-byte access',carriers=[],missing_evidence=[],engineering_partial=[])
 require(eq(x['sources'],src),'source definitions differ from locked fixture')
 historical=x.get('historical_A',{}).get('carrier',[]);q=QualifiedPacket.issue(m,key(src[0]['id']))
 if historical:
  z=historical[0];r=z['physical'];geometry_check(r,q,m);au=audit_four(r,q,m);require(eq(z['receipt'],r['typed_receipt']),'historical measured receipt differs from actual route')
  out['historical']=au;hc=journal_counts(path.with_suffix('.history_carrier_local.jsonl'),False).get(-1,{});require(hc.get('committed',0)==au['committed'] and hc.get('preview',0)==au['preview'],'historical actual journal count differs')
 else:
  hc=journal_counts(path.with_suffix('.history_carrier_local.jsonl'),False).get(-1,{})
  if hc:out['engineering_partial'].append(dict(scope='historical_A_unlinked',journal=dict(hc),reason='no completed historical physical receipt'))
 af=x.get('A_original_baseline');out['historical_A_complete_natural_eos']=bool(af and len(af['report']['rows'])==2 and all(r['completed_correct'] and r['learned_eos'] for r in af['report']['rows']))
 if not out['historical_A_complete_natural_eos']:out['missing_evidence'].append('historical_A_COMPLETE_natural_EOS_not_verified')
 if 'extension' in x:
  old=m.generation;record(body,'obs-'+src[1]['id'],src[1]['id'],states[src[1]['id']]);m=m.refresh();e=x['extension'];require(e['before_generation']==old and e['after_generation']==m.generation and old!=m.generation,'memory generation append changed unexpectedly')
  if x.get('protected_history_admitted'):
   t=x['stale_historical_read_refusal'];require(t['refused'] and t['zero_physical_ticks'] and t['owner_rollback_exact'],'stale historical receipt not rejected')
 else:out['missing_evidence'].append('B_extension_not_completed')
 plans={};selected={};linked=[];chart=x.get('extension',{}).get('after_chart_sha');bridge=x.get('B_bridge_sha');part=x.get('extension',{}).get('partition_sha')
 def one(ident,bp,a,label,cases,fit,modes,prior=None,expected=None):
  q=QualifiedPacket.issue(m,key(ident));r=a['physical'];g,p=geometry_check(r,q,m,bp);au=audit_four(r,q,m);require((prior is None or r['physical_digest']==prior['physical_digest'])==r['physical_replay_exact'],'same-current physical replay result misreported')
  require((expected is None or (r['post_complement_sha']==expected['post_complement_sha'] and r['post_rng']==expected['post_rng'] and eq(r['post_clock'],expected['post_clock'])))==r['complement_exact'],'post carrier complement replay result misreported')
  pa=panel_check(a,q,m,cases,fit,modes,chart,bridge,part);item=dict(label=label,physical=au,panel=pa,source_pin=q.packet.source_pin,projector_sha=r['projector_sha'],mode='preview_reverse' if r['mode']=='sham' else 'preview_stock',status=a['status'],reason=a.get('reason'),live_map_guard_recorded='current_map_guard' in r,stale_rng_negative_recorded='same_generation_stale_rng_negative' in r,counts=dict(preview=au['preview'],committed=au['committed']))
  if r['mode']=='sham':item['sham_numeric_diagnostic']=diagnostic_sham(r,q,m,g,p)
  linked.append(item);out['carriers'].append(item);return r
 for a in x.get('sources_fit',[]):
  ident=a['source'];plans[ident]=a['plan'];q=QualifiedPacket.issue(m,key(ident));require(a['source_pin']==q.packet.source_pin and a['field_sha']==q.packet.h_sha,'source FIT plan pin mismatch')
  for mode,z in a['attempts'].items():
   rr=one(ident,a['plan'],z,'D_fit',[c for c in fits if c['source']==ident],True,MODES_FIT)
   if a.get('selected')==mode:selected[ident]=rr
 for r in x.get('rounds',[]):
  for ident,z in r.get('replays',{}).items():one(ident,plans[ident],z,'round'+str(r['round']),[c for c in fits if c['source']==ident],True,MODES_FIT,selected[ident],selected[ident])
 for ident,z in x.get('sham_fit',{}).get('replays',{}).items():one(ident,plans[ident],z,'S_fit',[c for c in fits if c['source']==ident],True,MODES_FIT,selected[ident],selected[ident])
 for a in x.get('held',[]):
  ident=a['source'];hc=[c for c in held if c['source']==ident];first_reverse=None
  for k,z in a['replays'].items():
   one(ident,plans[ident],z,k+'_held',hc,False,MODES_HELD,selected[ident],selected[ident])
   if k in a['reverse']:first=one(ident,plans[ident],a['reverse'][k],k+'_held_sham',hc,False,MODES_SHAM,first_reverse,first_reverse);first_reverse=first if first_reverse is None else first_reverse
  if 'strict_reverse' in a:require(all(eq(a['strict_reverse'][k],strict_reverse(a['replays'][k]['physical'],a['reverse'][k]['physical'])) for k in a['strict_reverse']),'physical reverse match report differs')
 attempts=x.get('carrier_attempt_journal',[]);jc=journal_counts(path.with_suffix('.carrier_attempts_local.jsonl'),True);cursor=0
 for i,j in enumerate(attempts):
  cnt=j['counts'];logged=jc.get(i,{});require(all(logged.get(k,0)<=cnt[k] for k in ('preview','committed')),'journal contains more native ticks than live counter')
  matches=cursor<len(linked) and all(j[k]==linked[cursor][k] for k in ('source_pin','projector_sha','mode','counts'))
  if j.get('status')=='complete_native_carrier' and matches:
   require(all(logged.get(k,0)==cnt[k] for k in ('preview','committed')),'completed native carrier not completely journaled');cursor+=1
  else:
   out['engineering_partial'].append(dict(scope='attempt_'+str(i),status=j.get('status','pending'),counts=cnt,journal=dict(logged),reason=j.get('error','unlinked/current-incomplete native carrier')))
 require(cursor==len(linked),'completed physical records not linked to actual attempt journal')
 out['complete_linked_carriers']=cursor;out['linked_route_committed']=sum(z['counts']['committed'] for z in linked);out['linked_route_speculative']=sum(z['counts']['preview'] for z in linked);out['engineering_partial_reported_committed']=sum(z.get('counts',{}).get('committed',0) for z in out['engineering_partial']);out['engineering_partial_reported_speculative']=sum(z.get('counts',{}).get('preview',0) for z in out['engineering_partial']);out['speech_panels']=sum(z['panel']['panel_present'] for z in linked);out['speech_modes_verified']=sum(z['panel']['modes'] for z in linked);out['speech_unpersisted_work_possible']=any(z['status']=='refused' and str(z.get('reason','')).startswith('native_transport_refused') for z in linked) or bool(out['engineering_partial'])
 out['live_map_guard_recorded']=sum(z['live_map_guard_recorded'] for z in linked);out['stale_rng_negative_recorded']=sum(z['stale_rng_negative_recorded'] for z in linked)
 if out['live_map_guard_recorded']<len(linked):out['missing_evidence'].append('first_imported_carriers_lack_later_native_map_and_same_generation_rng_negative; offline_rebuild_complete_but_not_global_archive_guard')
 if not x.get('fit_gate'):out['missing_evidence'].append('held_not_admitted_or_not_run')
 if x['status']!='complete':out['missing_evidence'].append('full_candidate_and_held_admission_not_complete')
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(a.input),indent=2,allow_nan=False))
