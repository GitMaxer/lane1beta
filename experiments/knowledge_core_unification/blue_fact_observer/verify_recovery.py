"""Cross-audit actual native subwindows, decoder-visible suffix and retry parity."""
import argparse,collections,hashlib,json
from pathlib import Path
def read(p):
 with p.open()as f:return [json.loads(l)for l in f]
def req(v,m):
 if not v:raise RuntimeError(m)
def core_records(r):
 out=[]
 for x in r:
  if x['stage']=='training' and x['wave']==3:
   out.append(x);break
  y=dict(x)
  if y['stage']=='relation_token_result':
   y.pop('decoder_frame_ticks',None);y.pop('actual_windows',None)
  # Runtime digest and elapsed metadata differ across processes; report them,
  # do not collapse actual native input/read/score/teacher/clock differences.
  out.append(y)
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('failed',type=Path);p.add_argument('retry',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 x=read(a.failed);y=read(a.retry);req(x[-1]['status']=='FAIL'and x[-1]['error']=='actual token physical frames/clock' and y[-1]['status']=='COMPLETE','actual failure and retry terminal')
 ah=[next(z['sha256']for z in q if z['stage']=='initial_anchor')for q in (x,y)];req(ah[0]==ah[1],'exact pristine anchor reproduction')
 old,new=core_records(x),core_records(y);req(len(old)==len(new),'same actual training record lengths')
 differences=collections.Counter()
 for a0,b0 in zip(old,new):
  req(a0['stage']==b0['stage'],'same actual training stage order')
  for k in set(a0)|set(b0):
   if a0.get(k)!=b0.get(k):differences[a0['stage']+'.'+k]+=1
 cases=[];n=0;recovered=0;physical=0;decoder=0
 for z in y:
  if z['stage']=='relation_token_result':
   n+=1;req(z['physical_frame_ticks']==[t for w in z['actual_windows']for t in w['frame_ticks']],'actual training physical windows')
  if z['stage']!='panel' or z['tag']=='stock-initial':continue
  rows=[r for r in z['scoped']if r['stage']=='relation_token_result'];req(len(rows)==len(z['receipts']),'actual corrected native distribution inventory')
  for r,b in zip(rows,z['receipts']):
   req(r['physical_frame_ticks']==b['physical_frame_ticks'] and r['decoder_frame_ticks']==b['frame_ticks'] and r['actual_windows']==b['windows'] and r['clock_before']==b['tick_before'] and r['clock_after']==b['tick_after'],'actual two independent window observers disagree')
   extra=len(r['actual_windows'])-1
   recovered+=int(extra>0);physical+=len(r['physical_frame_ticks']);decoder+=len(r['decoder_frame_ticks'])
   cases.append(dict(key=z['key'],tag=z['tag'],pos=r['pos'],physical=r['physical_frame_ticks'],decoder=r['decoder_frame_ticks'],windows=r['actual_windows'],eventful=r['eventful'],recovery=extra))
 req(recovered>0,'actual recovery suffix not encountered')
 result=dict(initial_anchor=ah[0],exact_train_records=len(old),differences=dict(differences),native_training_tokens=n,free_token_receipts=len(cases),actual_recovered_tokens=recovered,total_physical_frame_ticks=physical,total_decoder_visible_ticks=decoder,actual_retry_terminal=y[-1],original_failed_terminal=x[-1],cases=cases)
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False));print({k:v for k,v in result.items()if k!='cases'})
if __name__=='__main__':main()
