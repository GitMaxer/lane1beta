"""Count actual Flat receipts per native process and cycle, not inferred compute."""
import argparse,collections,hashlib,json,gzip
from pathlib import Path
KEYS=('lessons','train_ticks','scored_SLL','free','free_ticks','teacher_prefix','teacher_ticks')
def one(path):
 counts=collections.Counter();last=None;raw_sha=hashlib.sha256();line_count=0;arm_terminals=[]
 with (gzip.open(path,'rb')if path.suffix=='.gz'else path.open('rb'))as f:
  for line in f:
   try:r=json.loads(line)
   except json.JSONDecodeError:break
   raw_sha.update(line);line_count+=1;last=r;stage=r['stage']
   if stage=='training':
    counts['lessons']+=len(r['lessons']);counts['train_ticks']+=r['physical_ticks'];counts['scored_SLL']+=r['scored']
   elif stage=='panel':counts['free']+=1;counts['free_ticks']+=r['actual']['physical_ticks']
   elif stage=='teacher_prefix':counts['teacher_prefix']+=1;counts['teacher_ticks']+=r['actual']['measured_physical_ticks']
   elif stage=='arm_terminal':arm_terminals.append({k:r[k]for k in ('credit_arm','A_exact','B_exact','A_held','B_held')})
  return dict(file=path.name,status=last.get('status')if last and last['stage']=='terminal'else 'PARTIAL',terminal=last if last and last['stage']=='terminal'else None,arms=arm_terminals,line_count=line_count,actual_raw_sha256=raw_sha.hexdigest(),**{k:counts[k]for k in KEYS})
def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d={str(i)+'-'+p.parent.parent.name+'-'+p.stem:one(p)for i,p in enumerate(a.paths)}
 complete=[x for x in d.values()if x['status']=='COMPLETE'];other=[x for x in d.values()if x['status']!='COMPLETE']
 def tally(xs):return dict(owners=len(xs),**{k:sum(x[k]for x in xs)for k in KEYS})
 result=dict(complete=tally(complete),failed_or_partial=tally(other),total=tally(list(d.values())),all=d,counting='Only recorded completed native training wave, free case and explicit teacher-prefix receipts; excludes partial physical steps without returned receipt and tiny isolated component tests. Real ticks recur across same-owner restored arms but are actual compute.')
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False));print({k:v for k,v in result.items()if k!='all'})
if __name__=='__main__':main()
