"""Independent detached actual native writer/source/geometry/acquisition rewalk."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
from audit_g11 import decode,cosine,norm,check_scores,phys
import source_property as sp
import panel_property as pp
def req(v,m):
 if not v:raise RuntimeError(m)
def transport_receipt(e,case):
 key=sp.parse(case['prompt'].encode()).key
 x,y=decode(e['input'],64),decode(e['delivered'],64)
 req(e['source']==case['key'],'source transport joins actual literal')
 if e['mode']=='stock':req(x==y,'stock native cue unchanged');return None
 req(e['observed_key']==list(key)and e['observed_dimension']==key[0][-1] and e['status']=='transported','transport only actual source property')
 c=cosine(x,y);angle=math.acos(max(-1,min(1,c)));ne=abs(norm(y)/norm(x)-1)
 req(abs(angle-.35)<2e-6 and ne<2e-6,'actual q norm and angle')
 d=sp.anchor(key,e['mode']);req(hashlib.sha256(d.tobytes()).hexdigest()==e['anchor_sha'],'exact frozen source-only anchor')
 xx=np.array(x);u=xx/np.linalg.norm(xx);t=d-(d@u)*u;ref=(np.linalg.norm(xx)*(math.cos(.35)*u+math.sin(.35)*t/np.linalg.norm(t))).astype(np.float32)
 req(np.array_equal(ref,np.array(y,dtype=np.float32)),'actual delivered source cue exact reconstructed')
 return angle,ne
def acquired(pre,post):
 return bool(not pre['exact'] and pre['ranks'][0]['eventful']and pre['ranks'][0].get('winner')!=pre['expected'][0] and post['exact'])
def audit(path,partial=False):
 dg=hashlib.sha256();start=None;terminal=None;lines=0;broken=False
 for l in Path(path).open('rb'):
  dg.update(l);lines+=1
  try:r=json.loads(l)
  except json.JSONDecodeError:
   broken=True
   if partial:continue
   raise
  if r['stage']=='start':req(start is None,'single actual start');start=r
  elif r['stage']=='terminal':terminal=r
 req(start and start['seed']==pp.SEED and tuple(start['arms'])==sp.MODES,'fixed prospective seed/source/arms')
 S,expected=pp.inventory();cases={r['key']:r for r in start['cases']}
 req(len(cases)==32 and set(cases)=={r['key']for r in expected},'complete actual fixed source cohort')
 for r in expected:
  q=cases[r['key']];req(all(q[k]==v for k,v in r.items()),'frozen exact raw grammar and hidden teacher inventory')
  ids=pp.SYMBOL_IDS if r['dimension']=='A'else pp.VALUE_IDS;labels=sp.SYMBOLS if r['dimension']=='A'else sp.VALUES
  req(not(set(q['prompt_ids'])&set(ids))and q['response_ids']==[ids[labels.index(r['response'])]],'actual opposite property BPE absent, singleton response')
 out=dict(seed=pp.SEED,raw_sha256=dg.hexdigest(),lines=lines,partial=partial,parse_failure=broken,arms={})
 for arm in sp.MODES:
  rr=[]
  for l in Path(path).open('rb'):
   try:r=json.loads(l)
   except json.JSONDecodeError:
    if partial:continue
    raise
   if r.get('arm')==arm:rr.append(r)
  ts=[r for r in rr if r['stage']=='arm_terminal']
  if not ts:req(partial,'missing complete native arm');continue
  req(len(ts)==1 and ts[0]['status']=='COMPLETE','single actual arm terminal');term=ts[0]
  writers=[r for r in rr if r['stage']=='writer'];waves=[r for r in rr if r['stage']=='training']
  req(len(writers)==96 and len(waves)==3,'actual 48 lessons/96 native token writes')
  total=dict(total=0.,ONSET=0.,STOP=0.,scored=0,ticks=0)
  for w,d in zip(waves,term['doses']):
   z=[r['receipt']for r in writers if r['wave']==w['wave']]
   schedule=pp.schedule(expected,w['wave']);req(w['lessons']==[r['key']for r in schedule] and len(z)==w['expected_positions']==32 and w['physical_ticks']==160 and sum(x['scored']for x in z)==w['scored'],'actual sealed native teacher schedule')
   for i,x in enumerate(z):
    case=cases[schedule[i//2]['key']];req(x['lesson_id']==f"wave{w['wave']}-{i//2}-{case['key']}"and x['position']==i%2 and x['target']==[case['response_ids'][0],50256][i%2],'actual teacher identity and EOS')
   expect=dict(ONSET=sum(x['w_applied']for x in z if x['position']==0),STOP=sum(x['w_applied']for x in z if x['position']==1),scored=w['scored'],ticks=w['physical_ticks'])
   expect['total']=expect['ONSET']+expect['STOP'];expect.update(mesh_vector=sum(x['actual_applied_norm']for x in z),temporal=sum(x['temporal_applied']for x in z),mesh=sum(x['mesh_applied']for x in z))
   req(all(abs(d[k]-v)<1e-8 for k,v in expect.items()),'actual native represented dose receipts')
   for k in total:total[k]+=expect[k]
  req(all(abs(total[k]-term['total_dose'][k])<1e-8 for k in total),'actual arm total dose')
  paircredit=[r for r in rr if r['stage']=='native_pair_credit'];rel=[r for r in rr if r['stage']=='relation_write'];ca=[r for r in rr if r['stage']=='ca3_write'];tr=[r for r in rr if r['stage']=='relation_trace']
  req(len(paircredit)==len(rel)==len(ca)==len(tr)==48,'actual paired teacher source / CA3 / trace inventory')
  row_keys=collections.defaultdict(set)
  for z,c,t in zip(rel,ca,tr):
   q=cases[c['key']];req(q['split']=='train' and z['source']==c['key']==t['source'] and z['row']==c['selected']==t['row'] and z['query_sha']==c['q']['sha256']and z['actual_stimulus_ids']==c['stimulus_ids'],'actual native source and row joins')
   req(z['raw_sha']==hashlib.sha256(q['prompt'].encode()).hexdigest()and set(c['stimulus_ids'])<=set(q['prompt_ids'])and c['response_content_ids']==q['response_ids'],'actual source BPE and teacher-only output writer')
   key=repr(sp.parse(q['prompt'].encode()).key);req(z['source_key']==key,'actual exact source-only row key')
   row_keys[c['selected']].add(key)
   if arm!='stock':req(z['route_key']==key and not z['cross_route_merge'] and len(row_keys[c['selected']])==1,'no cross-property row contamination')
  panels=[r for r in rr if r['stage']=='panel'];pre={r['key']:r for r in panels if r['tag']=='pre'};post={r['key']:r for r in panels if r['tag']=='post'}
  req(len(pre)==len(post)==32 and set(pre)==set(post)==set(cases),'actual complete one-read cases both before/after')
  full_scores=eval_ticks=0
  for r in panels:
   q=cases[r['key']];req(r['expected']==q['response_ids']+[50256]and r['inside_read_W']==r['W_after'],'no in-read projector actuation')
   cnt,_=check_scores(r);full_scores+=cnt;eval_ticks+=len(phys(r));req(len(phys(r))==r['actual']['physical_ticks'],'native actual physical ticks')
   req(r['exact']==(r['actual']['decision_ids']==r['expected'] and r['actual']['learned_eos'] and r['actual']['eventless_decisions']==0 and r['actual']['observed_output'].strip()==q['response']),'physical free actual surface output + EOS')
  for group in (pre,post):
   req(all(len({r[f]for r in group.values()})==1 for f in ('owner_after','W_after','rng_after','sidecar_after')),'same actual read-only panel owner/W/RNG/sidecar')
  req(all(r['owner_after']==start['owner']and r['W_after']==start['W'] for r in pre.values()),'same pristine owner across modes')
  req(all(r['owner_after']==term['owner']and r['W_after']==term['W'] for r in post.values()),'same acquired actual owner across post cases')
  restores=[r for r in rr if r['stage']=='arm_restored'];req(len(restores)==1 and restores[0]['owner']==start['owner']and restores[0]['W']==start['W']and restores[0]['tick']==start['tick'],'native pristine rollback exact')
  transport=[r for r in rr if r['stage']=='source_transport']+[q for r in panels for q in r['geometry']if q['stage']=='source_transport']
  norms=[]
  for e in transport:
   z=transport_receipt(e,cases[e['source']])
   if z:norms.append(z)
  if arm!='stock':req(norms,'actual typed/sham input transport evidence')
  else:req(not norms,'stock no source transport')
  by={}
  for direction in ('A_to_B','B_to_A'):
   by[direction]={}
   for split in pp.STRATA:
    ks=[k for k,q in cases.items()if q['direction']==direction and q['split']==split]
    d=dict(n=len(ks),strict_acquired=sum(acquired(pre[k],post[k])for k in ks),exact=sum(post[k]['exact']for k in ks),prior_eventful_wrong=sum(bool(pre[k]['ranks'][0]['eventful']and pre[k]['ranks'][0].get('winner')!=pre[k]['expected'][0]and not pre[k]['exact'])for k in ks))
    ref=term['summary']['by_direction'][direction][split]
    req(d['strict_acquired']==ref['strict_acquired']and d['exact']==ref['post_exact']and d['prior_eventful_wrong']==ref['prior_eventful_wrong'],'independent strict acquired-only counts')
    by[direction][split]=d
  links={}
  for link in sorted({r['link']for r in expected}):
   ks=[k for k,q in cases.items()if q['link']==link];links[link]=all(acquired(pre[k],post[k])for k in ks)
  req(sum(links.values())==term['summary']['complete_bidirectional_acquired_links'],'independent bidirectional link group gate')
  out['arms'][arm]=dict(dose=total,by_direction=by,all32_acquired=all(acquired(pre[k],post[k])for k in cases),bidirectional_acquired_links=links,actual_transports=len(norms),norm_error_max=max((x[1]for x in norms),default=None),angle_range=[min(x[0]for x in norms),max(x[0]for x in norms)]if norms else None,full_score_arrays=full_scores,eval_ticks=eval_ticks,CA3_row_source_groups={k:sorted(v)for k,v in row_keys.items()})
 if not partial:
  req(terminal and terminal['status']=='COMPLETE'and terminal['same_owner']and not terminal['release_permitted']and len(out['arms'])==4,'exact complete native owner terminal')
  d0=out['arms']['typed_cue']['dose'];gate={}
  for a in sp.MODES:
   if a=='typed_cue':continue
   d=out['arms'][a]['dose'];rel={k:abs(d0[k]-d[k])/max(d0[k],d[k])if max(d0[k],d[k])>0 else None for k in ('total','ONSET','STOP')}
   ok=d0['ticks']==d['ticks']and d0['scored']==d['scored']and all(v is not None and v<=.05 for v in rel.values())
   req(ok==terminal['actual_dose_compatibility'][a]['compatible'],'independent actual dose compatibility gate')
   gate[a]=dict(relative_difference=rel,compatible=ok)
  out['candidate_dose_compatibility']=gate
  req(terminal['qualified_candidate_on_this_seed']==(all(g['compatible']for g in gate.values())and out['arms']['typed_cue']['all32_acquired']and all(not out['arms'][a]['all32_acquired']for a in gate)),'independent conservative candidate gate')
  out['terminal']=dict(status=terminal['status'],qualified_candidate_on_this_seed=terminal['qualified_candidate_on_this_seed'],release_permitted=False)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--partial',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=audit(a.raw,a.partial);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n')
