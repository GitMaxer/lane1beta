"""Archived prefix math, no new physical ticks and no retroactive shortening."""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y509.budget import certify

def read(path,stage):
 raw=path.read_bytes();doc=json.loads(raw);assert doc['status']=='complete';result=[]
 for attempt in doc['attempts']:
  for rep,row in attempt.get('representations',{'stock':attempt}).items():
   plan=row['plan'];m=[[b['mass'] for b in z] for z in plan['batches']];tol=(1,10000000) if stage=='Y507' and rep=='real' else (0,1)
   for mode,arm in row['arms'].items():
    if mode in ('no_drive','stock_shadow'):continue
    earliest=None
    for i,rec in enumerate(arm['records'],1):
     r=rec['receipt'];ck=certify(m,r['cursor'],r['spent'],plan['budget'],tolerance=tol)
     if ck['status']=='terminal_budget_refusal' and earliest is None:earliest=(i,ck,r['chain'])
    if earliest is not None:
     assert arm['status']!='support_complete' and arm.get('route_status',arm['status'])!='support_complete'
     i,ck,chain=earliest;host=8*math.ceil(i/8);assert host<=arm['physical_ticks']
     saved=arm['physical_ticks']-host
    else:i=host=0;saved=0;ck=chain=None
    result.append(dict(source=attempt['source'],representation=rep,mode=mode,actual_status=arm['status'],physical_ticks=arm['physical_ticks'],earliest_prefix=i,hypothetical_host_ticks=host,avoidable_upper=saved,certificate=ck,chain=chain))
 return dict(stage=stage,seed=doc['seed'],raw_sha=sha256(raw).hexdigest(),rows=result)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--include-y507',action='store_true');a=p.parse_args();o=[]
 for stage,seeds in [('Y500',(28031,28033,28037)),('Y503',(28041,28043,28047))]+([('Y507',(28061,28063,28067))] if a.include_y507 else []):
  for s in seeds:o.append(read(a.root/f'zap-{stage.lower()}'/f'{s}.json',stage))
 summary={}
 for stage in sorted(set(x['stage'] for x in o)):
  rs=[r for x in o if x['stage']==stage for r in x['rows']];summary[stage]=dict(arms=len(rs),actual_physical_ticks=sum(r['physical_ticks'] for r in rs),certified_impossible=sum(r['earliest_prefix']>0 for r in rs),hypothetical_avoidable=sum(r['avoidable_upper'] for r in rs),earliest=min((r['earliest_prefix'] for r in rs if r['earliest_prefix']),default=None))
 a.out.write_text(json.dumps(dict(scope='archived prefix mathematical bound, no new physical outcome or actual saved ticks',summary=summary,owners=o),separators=(',',':'),allow_nan=False)+'\n');print(summary)
if __name__=='__main__':main()
