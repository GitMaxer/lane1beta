"""Actual neutral raw capture tamper controls, no new native ticks."""
import argparse,json,copy,tempfile
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y508.availability_adapter import load
from experiments.knowledge_core_unification.yellow.y501.tonic import pack,unpack
p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=json.loads(a.archive.read_text());out=[]
def first(x):return x['episodes'][0]['rows'][0]
def reach(x):r=first(x);r['reachable'][0]=not r['reachable'][0]
def stock(x):r=first(x);r['targets'][0]=not r['targets'][0]
def tonic(x):r=first(x)['local'][0];v=unpack(r['actual_tonic']).copy();v.flat[0]+=.125;r['actual_tonic']=pack(v)
def comparator(x):r=first(x)['local'][0];v=unpack(r['actual_v_s_pre_reset']).copy();v.flat[0]+=.1;r['actual_v_s_pre_reset']=pack(v)
def history(x):r=first(x);r['pre']['history'][-1][0]=not r['pre']['history'][-1][0]
def refractory(x):r=first(x)['local'][0];r['refr_matches_pre']=not r['refr_matches_pre']
for name,fn in [('reach',reach),('stock',stock),('actual_tonic',tonic),('comparator',comparator),('history',history),('refractory',refractory)]:
 x=copy.deepcopy(d);fn(x)
 with tempfile.TemporaryDirectory() as td:
  q=Path(td)/'mutated.json';q.write_text(json.dumps(x,separators=(',',':')))
  try:load(q)
  except ValueError as ex:out.append(dict(test=name,refused=True,reason=str(ex)))
  else:raise RuntimeError('mutated archive accepted '+name)
a.out.write_text(json.dumps(out,indent=2));print(out)
