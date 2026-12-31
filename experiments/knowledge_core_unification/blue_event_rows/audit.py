"""Audit actual witnessed event row and orthogonal source geometry."""
import argparse,base64,gzip,hashlib,json,math,statistics
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import chronology
def req(v,m):
 if not v:raise RuntimeError(m)
# Fixed finite Blue03M panel from the pinned GPT-2 BPE vocabulary. The
# original harness maps observed literal byte spans to these exact single IDs.
# This does not claim general BPE span recovery for arbitrary text.
PANEL_LITERAL_IDS={'Jack':3619,'Emma':18966,'Noah':18394,'Lucy':22162,'north':5093,'south':5366}

def validate_assignment_metadata(mode,g,expected_phase=None,legacy_baseline=False):
 if mode=='assignment_swap':
  req(expected_phase in ('train','eval'),'assignment phase must come from enclosing record')
  expected=('swapped','train') if expected_phase=='train' else ('true','eval')
  req((g.get('assignment'),g.get('phase'))==expected,'training-only assignment swap')
 elif 'assignment' in g or 'phase' in g:
  req(g.get('assignment')=='true' and g.get('phase')=='fixed','unchanged geometry assignment')
 else:
  req(legacy_baseline,'legacy assignment metadata permitted only on historical baselines')

def contiguous(ids,part):
 return bool(part) and any(ids[i:i+len(part)]==part for i in range(len(ids)-len(part)+1))
def exact_hex(v):
 return type(v)is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)
def literal_occurrence(raw,o):
 start,end=o['start'],o['end'];literal=o['literal']
 req(type(start)is int and type(end)is int and 0<=start<end<=len(raw) and type(literal)is str and raw[start:end]==literal.encode() and raw.count(literal.encode())==1,'exact unique observed literal byte span')
 return literal

def geometry_receipt(rec,mode,expected_phase,case,decl,location,legacy_baseline=False):
 g=rec.get('geometry')
 if rec.get('stage')!='scoped_cleanup' or g is None:return False
 req(type(g)is dict and rec.get('source')==case['key']==decl['source_id']==location['source_id'],'geometry source occurrence')
 raw=case['prompt'].encode();ids=tuple(case['prompt_ids']);context=literal_occurrence(raw,location)
 req(location['role']=='event_context' and context in ('north','south') and decl['prompt']==case['prompt'] and decl['raw_sha256']==sha(raw) and decl['requested_role']==case['source_role'] and decl['split']==case['split'] and decl['template']==case['template'] and decl['status']=='witnessed','exact geometry source declaration')
 req(g['binding']==('event_geometry' if mode=='assignment_swap' else mode) and g['event_scope']=='note_transfer_v1|event_location:'+context,'actual typed event scope and mode')
 validate_assignment_metadata(mode,g,expected_phase,legacy_baseline=legacy_baseline)
 req(exact_hex(g.get('mixed_q')) and g['mixed_q']==rec.get('actual_q_sha'),'actual transformed query hash join')
 req(all(type(i)is int and 0<=i<50257 for i in ids) and tuple(g.get('source_ids',()))==ids and all(type(i)is int for i in g['source_ids']),'ordered exact source BPE IDs')
 want=(PANEL_LITERAL_IDS[context],)
 ctx=tuple(g.get('context_ids',()))
 req(ctx==want and all(type(i)is int for i in ctx) and contiguous(ids,ctx) and ids.count(want[0])==1,'exact observed BPE location span')
 spans={}
 for o in decl['occurrences']:
  role=o['role'];literal=literal_occurrence(raw,o)
  req(role in ('giver','receiver') and role not in spans and literal in ('Jack','Emma','Noah','Lucy'),'exact distinct role occurrence')
  want=(PANEL_LITERAL_IDS[literal],)
  req(contiguous(ids,want) and ids.count(want[0])==1,'actual role token span')
  spans[role]=want
 req(set(spans)=={'giver','receiver'} and spans['giver']!=spans['receiver'] and g['role']==case['source_role'] and g['role'] in spans,'actual declared role geometry')
 provided=g.get('span_ids',{})
 req(set(provided)==set(spans) and all(tuple(provided[k])==v and all(type(i)is int for i in provided[k]) for k,v in spans.items()),'actual observed BPE role spans')
 return True

def audit_geometry(rows,mode,seed=3079):
 # Independently validate the complete chronology first. Top-level cleanup
 # belongs to an active training wave; nested post-A cleanup belongs to eval.
 result=chronology.check(rows,mode,seed)
 start=rows[0];cases={c['key']:c for c in start['cases']};locations={c['source_id']:c for c in start['context_declaration']};declarations={c['source_id']:c for c in start['source_declaration']}
 req(len(cases)==len(start['cases'])==51 and len(declarations)==len(start['source_declaration'])==51 and set(declarations)==set(cases) and len(locations)==len(start['context_declaration'])==48 and set(locations)=={k for k,c in cases.items() if c['split']!='negative'},'exact source inventory')
 legacy=seed==3079 and mode in ('scope_only','event_geometry');counts=Counter()
 def visit(x,key,phase):
  if x.get('stage')!='scoped_cleanup' or x.get('geometry') is None:return
  req(key in locations,'unqualified geometry source')
  if geometry_receipt(x,mode,phase,cases[key],declarations[key],locations[key],legacy):counts[phase]+=1
 for row in rows:
  if row['stage']=='scoped_cleanup':visit(row,row['source'],'train')
  if row['stage']=='panel':
   # chronology already proves no geometry in stock/negative/revoked.
   for child in row.get('scoped',()):visit(child,row['key'],'eval')
 req(counts['train']==result['counts']['train_geometry'] and counts['eval']==result['counts']['eval_geometry'] and result['all_known_post_geometry'],'complete observed train/eval geometry inventory')
 return result
def sha(x):return hashlib.sha256(x).hexdigest()
def verify(x):
 if isinstance(x,dict):
  if set(x)=={'shape','dtype','sha256','b64'}:
   b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype']))
   req(sha(b)==x['sha256'] and a.size==math.prod(x['shape']) and np.isfinite(a).all(),'actual tensor integrity')
  else:
   for v in x.values():verify(v)
 elif isinstance(x,list):
  for v in x:verify(v)
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:return [json.loads(l)for l in f]
def audit(path,mode,seed=3079,*,expected_raw_sha=None):
 with (gzip.open(path,'rb')if path.suffix=='.gz'else path.open('rb'))as f: rawsha=hashlib.file_digest(f,'sha256').hexdigest()
 if expected_raw_sha is not None:req(exact_hex(expected_raw_sha) and rawsha==expected_raw_sha,'trusted raw JSONL SHA mismatch')
 r=read(path);s=r[0];t=r[-1];req(s['stage']=='start'and s['mode']==mode and s['seed']==seed,'same prospective native cohort')
 cases={c['key']:c for c in s['cases']};locations={c['source_id']:c for c in s['context_declaration']};req(len(cases)==51 and len(locations)==48,'source inventory')
 anchor=next((x for x in r if x['stage']=='initial_anchor'),None)
 if anchor:req(anchor['body']['owner']==s['owner'] and sha(json.dumps(anchor['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==anchor['sha256'],'exact initial anchor')
 if t.get('status')!='COMPLETE':return {'status':'NOT_QUALIFIED','terminal':t,'stages':Counter(x['stage']for x in r),'anchor':anchor['sha256']if anchor else None,'raw_sha256':rawsha}
 train=[x for x in r if x['stage']=='training'];writes=[x for x in r if x['stage']=='scoped_ca3_write'];native=[x for x in r if x['stage']=='ca3_write'];traces=[x for x in r if x['stage']=='scoped_native_trace'];credits=[x for x in r if x['stage']=='native_pair_credit'];wr=[x for x in r if x['stage']=='writer']
 req(len(train)==3 and len(writes)==len(native)==len(traces)==len(credits)==96 and len(wr)==192,'complete balanced train schedule')
 req(all(len(x['lessons'])==32 and x['physical_ticks']==320 and x['expected_positions']==64 and len(set(x['lessons']))==32 for x in train),'physical equal wave budget')
 keys={};counts=Counter();tracestatus=Counter();targets=defaultdict(set)
 for w,n,t0,c in zip(writes,native,traces,credits):
  k=w['source'];case=cases[k];want=case['response_ids']+[50256]
  req(case['split']=='train' and w['row']==n['selected']==t0['row'] and k==n['key']==t0['source'] and w['input_stimulus_ids']==n['stimulus_ids'] and w['training_response_content_ids']==n['response_content_ids'] and t0['actual_training_target_ids']==want,'native write+trace source/teacher join')
  req([x['target_token_id']for x in c['actual']]==want and [x['prefix_ids']for x in c['actual']]==[[],want[:1]],'actual native teacher content+correct-prefix EOS')
  req(w['row']not in keys or keys[w['row']]==w['key'],'cross-source row alias')
  keys[w['row']]=w['key'];counts[w['admission']]+=1;tracestatus[t0['status']]+=1;targets[w['row']].add(want[0]);verify(n)
 req(len(keys)==16 and all(len(v)==1 for v in targets.values()),'same role two distinct witnessed event rows')
 req(all(k[0].startswith('note_transfer_v1|event_location:')for k in keys.values()),'event row scope')
 geometry_chronology=audit_geometry(r,mode,seed)
 by={};panels={};source_groups=defaultdict(list)
 ac={x['key']:x for x in r if x['stage']=='authority_check'}
 for z in r:
  if z['stage']!='panel':continue
  k=(z['tag'],z['key']);req(k not in panels,'unique panel case');verify(z['events']);raw=z['actual'];ticks=[e for e in z['events']if e['stage']=='physical'];req(len(ticks)==raw['physical_ticks']and len(z['ranks'])==len(z['receipts']),'actual tick and decision inventory')
  for row,receipt in zip(z['ranks'],z['receipts']):
   b=base64.b64decode(row['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all() and sha(b)==row['score_f32_sha256'],'actual full score SHA')
   if row['eventful']:
    req(int(v.argmax())==row['winner']==receipt['argmax'],'actual native full winner')
    if row['target']is not None:req(1+int(np.sum(v>v[row['target']]))==row['rank'],'actual native full rank')
  case=cases[z['key']];expected=case['response_ids']+[50256]if case['response']else []
  if expected:req(z['exact']==(raw['decision_ids']==expected and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==case['response']),'native exact EOS')
  sel=[x for x in z['scoped']if x['stage']=='scoped_selected_row' and x['authority']];aps=[x for x in z['scoped']if x['stage']=='scoped_apical' and x['row']is not None];trans=[x for x in z['scoped']if x['stage']=='context_transport'];dc=[x for x in z['events']if x['stage']=='decoder_component'];
  if z['tag']=='stock-initial':req(z['owner_after']==s['owner'] and not trans,'initial owner parity')
  else:
   req(z['owner_after']==t['final_owner'],'evaluation rollback')
   if z['tag']=='negative':req(not sel and not aps and not any(x['applied']for x in trans),'negative source authority refused')
   req(not trans,'no contextual transport active in event row test')
   if z['tag']=='context-revoked':req(not sel and not aps,'revoked event location no row authority')
  if z['tag']=='post-A':req(ac[z['key']]['selected']==[x['row']for x in sel],'actual selected authority receipt')
  first=z['ranks'][0];panels[k]={'exact':z['exact'],'expected_output':case['response'],'observed_output':raw['observed_output'],'first_eventful':first['eventful'],'first_correct':bool(expected and first['eventful']and first['winner']==expected[0]),'first_winner':first.get('winner'),'first_rank':first.get('rank'),'first_margin':first.get('margin'),'learned_eos':raw['learned_eos'],'ticks':raw['physical_ticks'],'authority':bool(sel),'unique_trace':bool(aps)and all(x['trace_status']=='unique'for x in aps),'trace_statuses':[x['trace_status']for x in z['scoped']if x['stage']=='scoped_apical'],'row':sel[0]['row']if sel else None,'applied':sum(x['applied']for x in trans),'decisions':raw['decision_ids'],'feature':first['feature_sha256'],'score':first['score_f32_sha256'],'presented':dc[0]['presented']['sha256']}
 req(Counter(k[0]for k in panels)=={'stock-initial':16,'post-A':48,'negative':3,'context-revoked':1},'complete test inventory')
 for split in ('train','heldout'):
  p={k[1]:x for k,x in panels.items()if k[0]=='post-A' and cases[k[1]]['split']==split};groups=defaultdict(list)
  for k,x in p.items():groups[k.replace('-north-','-place-').replace('-south-','-place-')].append(x)
  req(all(len(g)==2 for g in groups.values()),'complete paired same-role opposite locations')
  by[split]={'count':len(p),'exact':sum(x['exact']for x in p.values()),'first_correct':sum(x['first_correct']for x in p.values()),'first_eventful':sum(x['first_eventful']for x in p.values()),'learned_eos':sum(x['learned_eos']for x in p.values()),'authority':sum(x['authority']for x in p.values()),'unique_trace':sum(x['unique_trace']for x in p.values()),'applied':sum(x['applied']for x in p.values()),'joint_location_pairs':sum(all(x['exact']for x in g)for g in groups.values()),'location_pairs':len(groups),'distinct_presented_pairs':sum(len({x['presented']for x in g})==2 for g in groups.values()),'distinct_eventful_feature_pairs':sum(all(x['first_eventful']for x in g)and len({x['feature']for x in g})==2 for g in groups.values()),'same_selected_row_pairs':sum(g[0]['row'] is not None and g[0]['row']==g[1]['row']for g in groups.values()),'newly_exact_eventful_wrong':sum(x['exact'] and panels['stock-initial',k]['first_eventful'] and not panels['stock-initial',k]['exact']for k,x in p.items()if('stock-initial',k)in panels),'cases':p}
 return {'status':t['status'],'anchor':anchor['sha256'],'raw_sha256':rawsha,'geometry_chronology':geometry_chronology,'terminal':t,'train_ticks':sum(x['physical_ticks']for x in train),'teacher_positions':len(wr),'scored_updates':sum(x['scored']for x in train),'writes':counts,'trace_status':tracestatus,'source_keys':keys,'eval_ticks':sum(x['ticks']for x in panels.values()),'free':len(panels),'results':by,'negative':{k[1]:v for k,v in panels.items()if k[0]in ('negative','context-revoked')}}
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--seed',type=int,default=3079);a=p.parse_args();out={}
 for mode in ('scope_only','event_geometry','assignment_swap'):
  paths=[a.directory/(mode+'.jsonl.gz'),a.directory/(mode+'.jsonl')];path=next((x for x in paths if x.exists()),None)
  if path is not None:out[mode]=audit(path,mode,a.seed)
 print(json.dumps({'seed':a.seed,'paired_anchor':len(out)==3 and len({x['anchor']for x in out.values()})==1,'arms':out},indent=2,allow_nan=False))
if __name__=='__main__':main()
