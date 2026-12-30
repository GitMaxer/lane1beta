#!/usr/bin/env python3
"""Count acquired identity×queried-role links, not correlated paraphrases.
Uses exact independent audits already published by Ask-to-Test; no new native run.
"""
import argparse,collections,hashlib,json
from pathlib import Path
PINS={4051:'b06756a9d45f6007a0fd99b1fbf1c36111a072a24a2bdc64935b3e0a0e197caf',4057:'02bf1a2f53af2672b018db23c428119d15e0b5a6932ba3bad0827b9a6520df24'}
ARMS=('stock','key_only','source_cue','common_cue_sham');STRATA={'train','pair_only','grammar_only','both'}
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def read(seed,p):
 raw=p.read_bytes();need(hashlib.sha256(raw).hexdigest()==PINS[seed],'exact published independent audit');a=json.loads(raw);need(a['seed']==seed and a['complete']and a['structural_pass']and a['strict_held_acquisition_gate'],'prior genuine qualified runs')
 by={}
 for arm in ARMS:
  groups=collections.defaultdict(list);need(set(a['metrics'][arm])==STRATA,'four exact source strata')
  for stratum,info in a['metrics'][arm].items():
   need(len(info['winners'])==8,'exact source count')
   for source,target,winner,exact,gained in info['winners']:
    role=source.rsplit('-',1)[-1];need(role in ('sender','recipient')and type(exact)is bool and type(gained)is bool and (not gained or exact),'exact recorded acquired relation')
    groups[(target,role)].append(dict(source=source,stratum=stratum,target_id=target,winner_id=winner,exact=exact,gained=gained))
  need(len(groups)==8 and all(len(v)==4 and {r['stratum']for r in v}==STRATA for v in groups.values()),'8 identity-badge×role links, four realizations each')
  by[arm]={k:dict(rows=v,exact=sum(r['exact']for r in v),acquired=sum(r['gained']for r in v))for k,v in groups.items()}
 return by

def main():
 p=argparse.ArgumentParser();p.add_argument('--audit4051',type=Path,required=True);p.add_argument('--audit4057',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();d={4051:read(4051,args.audit4051),4057:read(4057,args.audit4057)}
 aggregates={};contrasts=[];all_groups=[]
 for arm in ARMS:
  cnt=collections.Counter();acq=collections.Counter()
  for seed,x in d.items():
   for (label,role),v in sorted(x[arm].items()):
    cnt[v['exact']]+=1;acq[v['acquired']]+=1;all_groups.append(dict(seed=seed,arm=arm,target_id=label,role=role,**v))
  aggregates[arm]=dict(exact_histogram={str(i):cnt[i]for i in range(5)},acquired_histogram={str(i):acq[i]for i in range(5)},all_four_exact=cnt[4],all_four_newly_acquired=acq[4])
 for seed,x in d.items():
  a,b=x['source_cue'],x['common_cue_sham'];need(set(a)==set(b),'same source and hidden identity badge links')
  for (label,role),r in sorted(a.items()):
   c=b[label,role];contrasts.append(dict(seed=seed,target_id=label,role=role,source=r['exact'],sham=c['exact'],source_all_new=r['acquired']==4,sham_all_new=c['acquired']==4))
 res=dict(audit_pins=PINS,native_owner_allocated=False,independent_new_efficacy=False,unit='known identity-badge × requested literal role, target badge itself role-invariant',total_links=16,aggregate=aggregates,contrasts=contrasts,source_full_only=sum(x['source']==4 and x['sham']!=4 for x in contrasts),sham_full_only=sum(x['sham']==4 and x['source']!=4 for x in contrasts),both_full=sum(x['sham']==x['source']==4 for x in contrasts),neither_full=sum(x['sham']!=4 and x['source']!=4 for x in contrasts),all_source_link_receipts=all_groups)
 need([aggregates[a]['all_four_exact']for a in ARMS]==[2,7,12,9] and [res[k]for k in ('source_full_only','sham_full_only','both_full','neither_full')]==[5,2,7,2],'independently verified grouped counters')
 with args.out.open('x')as f:json.dump(res,f,sort_keys=True,indent=2,allow_nan=False)
 print(json.dumps({k:v for k,v in res.items()if k not in ('all_source_link_receipts','contrasts')},sort_keys=True))
if __name__=='__main__':main()
