"""Independent exact-source, row, physical read and selection audit for G2/3433."""
from collections import Counter,defaultdict
import argparse,base64,hashlib,json
import numpy as np
from pathlib import Path

def require(v,m):
 if not v:raise RuntimeError(m)
def verified_tensor(z):
 if not z:return None
 b=base64.b64decode(z['b64'],validate=True);require(hashlib.sha256(b).hexdigest()==z['sha256'],'exact native array bytes');return z['sha256']
def source_summary(rows):
 counts=Counter();detail=[]
 for r in rows:
  if r['stage']!='panel':continue
  cleanup=[(verified_tensor(e['pole']),e['top_index']) for e in r['events']if e['stage']=='ca3_cleanup'and e['top_index']>=0]
  sels=[e for e in r['events']if e['stage']=='selected_query'];require(len(sels)==1,'one actual selected query')
  e=sels[0];keys=[]
  for n,p in enumerate(e['poles']):
   sh=verified_tensor(p);ix={i for h,i in cleanup if h==sh};native=e['indices'][n]if len(e['indices'])>n else None
   label='unique_match' if len(ix)==1 and native in ix else 'unique_mismatch'if len(ix)==1 else 'ambiguous'if ix else 'no_actual_positive_cleanup'
   counts[(r['tag'],r['category'],label)]+=1;keys.append(dict(sha=sh,matching_cleanup=sorted(ix),telemetry=native,status=label))
  require(all(z['full_vocabulary_count']==50257 for z in r['ranks']),'actual full vocab')
  for rank,receipt in zip(r['ranks'],r['receipts']):
   b=base64.b64decode(rank['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');require(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==rank['score_f32_sha256'],'actual complete score bytes')
   if rank['eventful']:require(int(v.argmax())==rank['winner']==receipt['argmax'],'actual native free rank')
  if r['expected'] is not None:require(r['exact']==(r['actual']['decision_ids']==r['expected'] and r['actual']['learned_eos'] and r['actual']['eventless_decisions']==0 and r['actual']['content_exact']),'full native exact content+EOS')
  detail.append(dict(source=r['key'],tag=r['tag'],category=r['category'],selected=keys,first_eventful=r['ranks'][0]['eventful'],exact=r['exact'],ranks=[z['winner'] for z in r['ranks']],physical_ticks=r['actual']['physical_ticks']))
 return dict(counts=[dict(tag=k[0],category=k[1],status=k[2],n=n)for k,n in sorted(counts.items())],detail=detail)
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path);p.add_argument('--prefix',action='store_true');a=p.parse_args()
 groups=defaultdict(list);start=terminal=None;digest=hashlib.sha256();n=0
 with a.raw.open('rb') as f:
  for line in f:
   try:r=json.loads(line)
   except json.JSONDecodeError:
    if a.prefix:break
    raise
   digest.update(line);n+=1
   if r['stage']=='start':require(start is None,'one start');start=r
   if r['stage']=='terminal':terminal=r
   if 'arm'in r:groups[r['arm']].append(r)
 require(start and start['seed']==3433,'frozen seed')
 train={r['key']:r for r in start['cases']if r['split']=='train'};require(len(train)==96,'exact 96 train')
 eval_ids=set(start['eval_inventory']);require(len(eval_ids)==56,'56 case eval inventory')
 # V6 independent audit identified that former novel_relation label varies context only.
 from crossed_panel import relation_key
 known_full={relation_key(z['prompt'].encode())for z in train.values()};known_core={(k[0],k[2])for k in known_full}
 source_novelty=Counter()
 for z in start['cases']:
  if z['key'] not in eval_ids:continue
  k=relation_key(z['prompt'].encode());source_novelty[(z['category'],'known_full'if k in known_full else 'known_core_new_context'if (k[0],k[2])in known_core else 'new_core')]+=1
 require(source_novelty[('novel_relation_combination','known_core_new_context')]==16,'actual literal V4 reinterpretation: context-only novelty')
 out={}
 for arm,rs in groups.items():
  counts=Counter(r['stage']for r in rs);arms=[r for r in rs if r['stage']=='arm_terminal'];complete=len(arms)==1
  if not complete and not a.prefix:raise RuntimeError('incomplete arm')
  writes=[r for r in rs if r['stage']=='relation_write'];traces=[r for r in rs if r['stage']=='relation_trace'];read=[r for r in rs if r['stage']=='relation_read'];panel=[r for r in rs if r['stage']=='panel'];a0=source_summary(rs)
  for w,t in zip(writes,traces):
   require(w['source']==t['source'] and w['row']==t['row'] and w['raw_sha']==train[w['source']]['raw_sha'],'actual source/write/trace join')
  if complete:
   require(len(writes)==len(traces)==96 and len({w['source']for w in writes})==96 and len(panel)==112,'all native dose receipts');require(set(r['key']for r in panel if r['tag']=='pre')==set(r['key']for r in panel if r['tag']=='post')==eval_ids,'identical actual eval inventory');require(counts['arm_restored']==1,'exact pristine restore')
  native=[r for r in rs if r['stage']=='ca3_write'];trainrows=[r for r in rs if r['stage']=='training'];writer=[r['receipt']for r in rs if r['stage']=='writer']
  if complete:
   require(len(native)==len(writes)==96 and len(trainrows)==3 and sum(r['physical_ticks']for r in trainrows)==960 and len(writer)==192,'actual native wave/writer inventory')
   for w,n in zip(writes,native):require(w['source']==n['key']and w['row']==n['selected']and w['query_sha']==verified_tensor(n['q'])and w['actual_stimulus_ids']==n['stimulus_ids'],'exact actual native writer source/row/q/SDR join')
   for j,(wa,wb) in enumerate(zip(writes,writes[1:]),start=1):
    if j%32:require(wa['bank_after']==wb['bank_before']and wa['side_after']==wb['side_before'],'continuous actual bank/route chain within wave')
  row_keys=defaultdict(set);route_keys=defaultdict(set)
  for w in writes:row_keys[w['row']].add(w['source_key']);route_keys[w['row']].add(w['route_key'])
  out[arm]=dict(complete=complete,events=dict(counts),train_writes=len(writes),train_distinct=len({w['source']for w in writes}),cross_source_conflicts=sum(len(s)>1 for s in row_keys.values()),cross_route_conflicts=sum(len(s)>1 for s in route_keys.values()),native_trace_status=dict(Counter(t['status']for t in traces)),final_trace_status=dict(Counter({t['row']:t['status']for t in traces}.values())),actual_writer_scored=sum(bool(z['scored'])for z in writer),actual_W_dose=sum(float(z['w_applied'])for z in writer),actual_train_ticks=sum(z['physical_ticks']for z in trainrows),native_read=dict(Counter(('fallback'if r['fallback'] else 'eligible') for r in read)),native_cleanup_provenance=a0,terminal=arms[0]if complete else None)
 require(a.prefix or terminal and terminal['status']=='COMPLETE'and set(out)==set(start['arms']),'terminal/all planned arms')
 report=dict(source_novelty=[dict(original_category=k[0],literal_novelty=k[1],n=v)for k,v in sorted(source_novelty.items())],raw_sha256=digest.hexdigest(),raw_lines=n,status='COMPLETE'if terminal else 'PREFIX_NOT_EFFICACY',arms=out,terminal=terminal)
 a.out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');print({k:{'complete':v['complete'],'writes':v['train_writes'],'counts':v['native_cleanup_provenance']['counts']}for k,v in out.items()})
if __name__=='__main__':main()
