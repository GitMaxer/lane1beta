"""Fresh replication with strict A-gate abstention and independent source cohorts."""
import argparse,collections,hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'P14'))
from audit_phase_v2 import score_panel,audit,req,sha,canon
def first(path):
 with path.open('rb') as f:return json.loads(next(f))
def audit_rep(raw,prior_a,prior_b):
 start=first(raw);req(start['seed']==3681,'fixed fresh seed')
 cases={c['key']:c for c in start['cases']};decl={d['source_id']:d for d in start['source_declaration']}
 req(len(cases)==len(decl)==51 and set(cases)==set(decl),'unique declared source inventory')
 def inputs(s):return ({sha(c['prompt'].encode()) for c in s['cases']},{tuple(c['prompt_ids'])for c in s['cases']})
 rawset,bpes=inputs(start);req(len(rawset)==len(bpes)==51,'source uniqueness')
 for k,c in cases.items():
  d=decl[k];r=c['prompt'].encode();req(d['prompt']==c['prompt'] and d['raw_sha256']==sha(r) and d['split']==c['split'] and d['requested_role']==c['source_role'],'source literal/query/split')
  for o in d['occurrences']:req(r[o['start']:o['end']].decode()==o['literal'],'actual literal span')
  if c['split']!='negative':
   chosen=[o['literal']for o in d['occurrences']if o['role']==c['source_role']];req(len(chosen)==1 and d['status']=='witnessed','actual witnessed role')
   if k.startswith('B-'):req(c['response'].lower() not in c['prompt'].lower() and c['response_ids'][0] not in c['prompt_ids'],'actual hidden B absent')
   else:req(c['response']==chosen[0],'actual A identity')
 for p in (prior_a,prior_b):
  a,b=inputs(first(p));req(not rawset&a and not bpes&b,'explicit independent source/BPE disjoint')
 last=None
 with raw.open('rb') as f:
  for line in f:last=json.loads(line)
 req(last and last['stage']=='terminal','no partial promotion')
 if last['status']=='COMPLETE':
  result=audit(raw,prior_b);result['prior_source_disjoint_both']=True
  a=result['arms'];result['independent_replication_positive']=a['phase_capped']['B_exact']>max(a['slack_capped']['B_exact'],a['sham_capped']['B_exact']) and a['phase_capped']['A_exact']==24
  result['release_reasons']=['strict joint A24+B24 not achieved','source-disjoint phase efficacy replication negative' if not result['independent_replication_positive']else 'independent production qualification requires additional evidence','temporal/event/physiology unmatched','no independently stored W delta arrays or sham error arrays; exact native writer scalar/hash joins, not raw W reconstruction']
  return result
 req(last['release_permitted'] is False,'no release on failure')
 if last['status']!='A_NOT_QUALIFIED':return dict(status=last['status'],terminal=last,qualification=False,prior_source_disjoint_both=True,raw_sha=sha(raw.read_bytes()))
 # Negative A gate: validate all physical panels and training source/teacher joins.
 h=hashlib.sha256();counter=collections.Counter(); panels=collections.defaultdict(dict); writers=[];ca3=[];traces=[];credits=[];train=[];ck=[]
 for line in raw.open('rb'):
  h.update(line);r=json.loads(line);s=r['stage'];counter[s]+=1
  req(not r.get('credit_arm'),'B forbidden after failed A gate')
  if s=='panel':
   key=r['key'];req(key not in panels[r['tag']] and r['split']==cases[key]['split'] and r['expected']==cases[key]['response_ids']+[50256],'same exact A cohort')
   panels[r['tag']][key]=score_panel(r,cases[key])
  elif s=='writer':writers.append(r['receipt'])
  elif s=='scoped_ca3_write':ca3.append(r)
  elif s=='scoped_native_trace':traces.append(r)
  elif s=='native_pair_credit':credits.append(r)
  elif s=='training':train.append(r)
  elif s=='A_checkpoint':ck.append(r)
 req(len(writers)==2*len(ca3)==2*len(traces)==2*len(credits),'actual train slots')
 req(all(a['w_after']==b['w_before'] for a,b in zip(writers,writers[1:])),'native W lineage')
 for i,(w,t,c) in enumerate(zip(ca3,traces,credits)):
  k=w['source'];req(t['source']==k and cases[k]['split']=='train' and eids(cases[k])==t['actual_training_target_ids']==[z['target_token_id']for z in c['actual']]==[z['target']for z in writers[i*2:i*2+2]],'actual native teacher join')
 req(last['B_started'] is False and not counter['arm_start'] and not counter['live_W'],'B strictly not started')
 pre=panels['pre-A-same-mode'];req(len(pre)==24,'pristine complete A')
 if last.get('reason')=='already_all_exact_before_A':
  req(all(x['exact'] for x in pre.values()) and not writers and last['clock']==0,'already acquired refuse')
 else:
  req([c['lessons'] for c in ck]==[96,192,288] and len(writers)==576 and sum(x['physical_ticks'] for x in train)==2880 and last['clock']==2880,'complete bounded failed A schedule')
  for c in ck:
   post=panels[f'post-A-{c["lessons"]}'];req(set(post)==set(pre) and sum(x['exact'] for x in post.values())==c['exact']<24 and c['full_24'] is False and c['clock']==10*c['lessons'],'same complete A checkpoint fail')
 return dict(status='A_NOT_QUALIFIED',raw_sha=h.hexdigest(),records=sum(counter.values()),prior_source_disjoint_both=True,qualification=False,terminal=last,cohort_sha=sha(canon(start['source_declaration'])),checkpoints=ck,actual_A_W_path=math.fsum(x['w_applied']for x in writers),native_train_ticks=sum(x['physical_ticks']for x in train),panels=panels,full_scores=sum(x['scores'] for p in panels.values() for x in p.values()),physical_eval_ticks=sum(x['ticks'] for p in panels.values() for x in p.values()))
def eids(c):return c['response_ids']+[50256]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('prior_a',type=Path);p.add_argument('prior_b',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 x=audit_rep(a.raw,a.prior_a,a.prior_b);a.out.write_text(json.dumps(x,indent=2,allow_nan=False));print(x.get('status',x['terminal']['status']),x['raw_sha'])
