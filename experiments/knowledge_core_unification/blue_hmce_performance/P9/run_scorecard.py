#!/usr/bin/env python3
"""Evaluate frozen archived receipt adapters or an explicit normalized future adapter."""
from pathlib import Path
import argparse,json
from qualification import evaluate,comparable,req,sha,canonical
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--g10-raw',type=Path);p.add_argument('--ask-raw',type=Path);p.add_argument('--ask-audit',type=Path);p.add_argument('--normalized',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--index-out',type=Path)
 a=p.parse_args()
 if a.normalized:
  req(not any((a.g10_raw,a.ask_raw,a.ask_audit)),'choose normalized or exact archive adapters');studies=json.loads(a.normalized.read_text())
  if isinstance(studies,dict):studies=[studies]
 else:
  req(all((a.g10_raw,a.ask_raw,a.ask_audit)),'actual archive paths required');from archive_adapters import p6,p7,g10,ask
  studies=[p6(),*p7(),g10(a.g10_raw),ask(a.ask_raw,a.ask_audit)]
 facts=[evaluate(d,adapter_verified=not bool(a.normalized))for d in studies]; cross=[]
 for i,d in enumerate(studies):
  for e in studies[i+1:]:
   x=next(iter(d['arms'].values()))['identity'];y=next(iter(e['arms'].values()))['identity'];ok,reasons=comparable(x,y);cross.append(dict(left=d['study'],right=e['study'],comparable=ok,reason=reasons,score_delta=None))
 result=dict(schema='native-qualification-scorecard-v1',studies=facts,cross_study=cross,release_permitted=False)
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 if a.index_out:a.index_out.write_text(json.dumps(studies,indent=2,allow_nan=False)+'\n')
 print([(d['study'],[(c['candidate'],c['verdict'])for c in d['comparisons']])for d in facts])
