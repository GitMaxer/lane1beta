"""Independent post-selection historical outcome audit only.

This script MUST NOT feed any forecast; utility input extraction is separate,
training-only, and already frozen. Actual archived full-vocab winner and EOS.
"""
import base64,hashlib,json,pathlib,sys
import numpy as np

def audit(p,expected):
 h=hashlib.sha256();cases={};panels={};raw_rows=0;eventful=0;selection_seen=False;train_ticks=None
 with p.open('rb')as f:
  for l in f:
   h.update(l);x=json.loads(l)
   if x['stage']=='start':cases={r['key']:r for r in x['cases']if r['split']=='held_wrapper'}
   elif x['stage']=='selection':assert x['selection_preheld'];selection_seen=True
   elif x['stage']=='panel':
    tag=x['tag'];k=x['key'];assert k in cases and (tag=='A'or selection_seen) and (tag,k)not in panels
    a=x['actual'];want=cases[k]['response_ids']+[50256];ok=a['decision_ids']==want and a['learned_eos']and a['eventless_decisions']==0 and a['observed_output'].strip()==cases[k]['response']
    assert bool(ok)==x['exact'];panels[tag,k]=bool(ok)
    assert len(x['ranks'])==len(x['receipts'])==len(a['raw_decisions'])
    for r,c,d in zip(x['ranks'],x['receipts'],a['raw_decisions']):
     raw=base64.b64decode(r['score_f32_b64'],validate=True);s=np.frombuffer(raw,'<f4');assert s.shape==(50257,)and np.isfinite(s).all()and hashlib.sha256(raw).hexdigest()==r['score_f32_sha256'];raw_rows+=1
     assert r['eventful']==c['eventful']==d['eventful']
     if r['eventful']:
      assert int(s.argmax())==r['winner']==c['argmax']==d['argmax'];eventful+=1
   elif x['stage']=='terminal':train_ticks=x['train_ticks'];assert x['status']=='COMPLETE'
 assert h.hexdigest()==expected['raw_sha256'] and train_ticks==1200 and len(cases)==36 and len(panels)==90
 old=[k for k in cases if int(k.split('-')[1])<2];new=[k for k in cases if int(k.split('-')[1])>=2]
 def metric(tag):return {'old':sum(panels[tag,k]for k in old),'new':sum(panels[tag,k]for k in new),'all':sum(panels[tag,k]for k in old+new),'retained_A':sum(panels['A',k]and panels[tag,k]for k in old),'retained_B_old':sum(panels['B',k]and panels[tag,k]for k in old),'retained_B_new':sum(panels['B',k]and panels[tag,k]for k in new),'old_recovered_from_B':sum(not panels['B',k]and panels[tag,k]for k in old),'new_recovered_from_B':sum(not panels['B',k]and panels[tag,k]for k in new)}
 B,F=metric('B'),metric('rehearsal');assert all(B[k]==expected['B'][k]and F[k]==expected['final'][k]for k in B);assert sum(panels['A',k]for k in old)==expected['A_exact']
 return dict(raw_sha256=h.hexdigest(),training_ticks=train_ticks,full_vocab_score_rows_checked=raw_rows,eventful_argmax_exact=eventful,A_exact=expected['A_exact'],B=B,final=F,held_panels=len(panels),scope='separate historical outcome verification, NEVER utility input')
if __name__=='__main__':
 root=pathlib.Path(sys.argv[1]);audits=pathlib.Path(sys.argv[2]);out={}
 for arm in ('benefit_old','risk_old','random_old'):
  q=json.loads((audits/f'3719-{arm}.audit.json').read_text());out[arm]=audit(root/f'3719-{arm}.jsonl',q)
 pathlib.Path(sys.argv[3]).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
