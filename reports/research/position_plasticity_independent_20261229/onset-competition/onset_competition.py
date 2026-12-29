"""Cross actual pre/post native W with actual first-event reads; diagnostic only."""
import argparse,hashlib,json,time,math
from pathlib import Path
import torch
from independent_run import fresh_setup, with_cap, train_arm, Gate, edit
from timing_control import recovery_probe
from drift_run import state
from probe import clock, sha, PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256
import lane_run as lr
G,Q,P=11376,5897,3108
TRACK=(G,Q,P,50256)
BOUNDS=((0,64),(64,128),(128,384),(384,512),(512,516))
def literal_probe():
 f=recovery_probe(0)
 return edit(f,[("vocab_size=len(ids),recovery_dwell=", "vocab_size=len(ids),read=vals(l.decoder_input(l.last_features)),track_ids=list(_track),track_logits=[float(lg[ids.index(t)]) for t in _track],recovery_dwell=")],"onset-literal-numeric",dict(_track=TRACK))
def snapshot(c):
 l=c.spiking_language_loop
 assert l.w_projector.shape==(516,50257) and len(l.token_ids)==50257
 return l.w_projector.detach().clone(),list(l.token_ids)
def crossed(a,b,w0,w1,ids):
 # a,b are actual first-event reads; no synthetic state is sent to organism.
 cols=[ids.index(t) for t in TRACK]
 x=[torch.tensor(z['read'],dtype=w0.dtype) for z in (a,b)]
 out=[]
 for i,read in enumerate(x):
  for j,w in enumerate((w0,w1)):
   full=read@w
   if i==j:
    z=(a,b)[i]
    assert sha(full)==z['full_logit_sha'], (i,sha(full),z['full_logit_sha'])
   values=[float(full[k]) for k in cols]
   blocks=[[float(v) for v in read[s:t]@w[s:t,cols]] for s,t in BOUNDS]
   assert max(abs(sum(b[k] for b in blocks)-values[k]) for k in range(len(cols)))<1e-4
   margins=[values[0]-values[1],values[0]-values[2]]
   out.append(dict(read_stage=i,W_stage=j,logit_sha=sha(full),argmax=ids[int(full.argmax())],garden_rank=1+int((full>full[cols[0]]).sum()),quiet_rank=1+int((full>full[cols[1]]).sum()),scores=values,margins=margins,blocks=blocks))
 m=[z['margins'] for z in out] # 00,01,10,11
 terms=[dict(total=m[3][k]-m[0][k],W_only=m[1][k]-m[0][k],read_only=m[2][k]-m[0][k],interaction=m[3][k]-m[2][k]-m[1][k]+m[0][k]) for k in range(2)]
 return dict(cross=out,terms=terms,read_cos=float(torch.nn.functional.cosine_similarity(*x,dim=0)),read_sha=[sha(y) for y in x])
def literal_rows(o,c,base,p):
 result=[]
 for z in base['free']:
  q=p(o,c,z['source'],z['targets'],z['history'],False,max_tokens=5)
  r=q['rows'][0];assert r['pos']==0 and r['prefix']==[]
  r['full_logit_sha']=r['logit_sha']
  result.append(dict(source=q['source'],history=q['history'],expected=q['targets'],decisions=q['decisions'],complete=q['complete'],ticks=q['ticks'],first=r))
 return result
def role_first(q):
 z=q['distributions'][0];assert z['pos']==0 and not z['prefix'];return z
def check_panel(rows,old):
 assert len(rows)==len(old)==26
 for x,y in zip(rows,old):
  assert json.loads(json.dumps([x[k] for k in ('i','source','history','source_mode','decoder','lease_owner')],ensure_ascii=False))==[y[k] for k in ('i','source','history','source_mode','decoder','lease_owner')]
  assert [d['full_logit_sha'] for d in x['distributions']]==[d['full_logit_sha'] for d in y['distributions']]
def run(a):
 with_cap()
 refpath=a.raw/f'fresh_{a.seed}_stock.json';ref=json.loads(refpath.read_text())['result']
 o,c,base,_,hf,owners,data,positions,wt,anchor,B=fresh_setup(a,a.seed)
 assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==ref['base']
 pre=state(c);assert pre==ref['pre_state'];w0,ids=snapshot(c)
 before=ref['before'];assert len(before)==26 and state(c)==pre
 p=literal_probe();lit0=literal_rows(o,c,base,p);assert state(c)==pre
 b=clock(c);tr=train_arm(o,c,hf,owners,data,base,Gate('stock'));tr_ticks=clock(c)-b
 post=state(c);assert post==ref['post_state'];w1,ids1=snapshot(c);assert ids==ids1
 after=ref['after'];assert len(after)==26 and state(c)==post
 lit1=literal_rows(o,c,base,p);assert state(c)==post
 rr=[]
 for q,r in zip(before,after):
  assert (q['i'],q['source'],q['source_mode'],q['expected'],q['lease_owner'])==(r['i'],r['source'],r['source_mode'],r['expected'],r['lease_owner'])
  if q['i']>=6:continue
  x,y=role_first(q),role_first(r)
  row=dict(i=q['i'],cue=q['source_mode'],source=q['source'],history=q['history'],expected=q['expected'],owner=q['lease_owner'],fresh=[x['fresh'],y['fresh']],argmax=[x['decision_argmax'],y['decision_argmax']],rank=[x['rank'],y['rank']],complete=[q['byte_complete'],r['byte_complete']])
  assert q['lease_owner']==r['lease_owner']==q['expected_owner']
  if x['fresh'] and y['fresh']:row.update(crossed(x,y,w0,w1,ids))
  rr.append(row)
 ll=[]
 for q,r in zip(lit0,lit1):
  assert (q['source'],q['history'],q['expected'])==(r['source'],r['history'],r['expected'])
  x,y=q['first'],r['first']
  row=dict(source=q['source'],history=q['history'],expected=q['expected'],fresh=[x['fresh'],y['fresh']],argmax=[x['argmax'],y['argmax']],rank=[x['rank'],y['rank']],complete=[q['complete'],r['complete']],decisions=[q['decisions'],r['decisions']])
  if x['fresh'] and y['fresh']:row.update(crossed(x,y,w0,w1,ids))
  ll.append(row)
 ticks=base['physical_ticks']+wt+tr_ticks+sum(q['ticks'] for q in anchor['rows']+lit0+lit1)
 return dict(source=PIN,source_digest=runtime_source_sha256(),seed=a.seed,stock_archive_sha256=hashlib.sha256(refpath.read_bytes()).hexdigest(),W_before_sha=sha(w0),W_after_sha=sha(w1),W_delta=float((w1-w0).norm()),token_order_size=len(ids),track=list(TRACK),bounds=BOUNDS,physical_ticks=ticks,sll=int(c.spiking_language_loop.total_updates),archived_panel_queries=len(before)+len(after),actual_role_replays=0,actual_literal_replays=len(lit0)+len(lit1),physical_role_first=rr,physical_literal_first=ll,rollback=True,role_training_ticks=tr_ticks)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);path=a.out/f'onset_{a.seed}.json';path.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2)+'\n');print('FINISHED',a.seed,r['physical_ticks'],r['sll'],r['archived_panel_queries'],hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
