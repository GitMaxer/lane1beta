"""Adversarial raw archive mutation audit, no native work."""
import argparse,json,copy,tempfile
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y487.audit import run
from experiments.knowledge_core_unification.yellow.y485.online import pack,unpack

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=json.loads(a.archive.read_text());out=[]
 def first(x):return x['attempts'][0]['arms']['correct']['records'][0]
 def base(x):
  r=first(x)['branch_rows'][0];v=unpack(r['raw_input']).copy();v.flat[0]+=np.float32(.1);r['raw_input']=pack(v)
 def history(x):
  r=first(x)['pre']['history'];r[-1][0]=not r[-1][0]
 def source(x):x['attempts'][0]['source_pin']='0'*64
 def event(x):
  rows=x['attempts'][0]['arms']['correct']['records'];r=next(q['receipt'] for q in rows if any(q['receipt']['events']));v=unpack(r['frame']['source']).copy();v[:]=-1;r['frame']['source']=pack(v)
 def field(x):
  x['attempts'][0]['arms']['correct']['field']['max_error']+=.01
 def strict(x):
  x['attempts'][0]['strict']['strict']=not x['attempts'][0]['strict']['strict']
 def tail(x):
  x['attempts'][0]['arms']['correct']['tail'][0]['tick']+=1
 for name,fn in [('raw_base',base),('future_history',history),('source_pin',source),('current_event',event),('field_receipt',field),('strict_pair',strict),('trailing_tick',tail)]:
  x=copy.deepcopy(d);fn(x)
  with tempfile.TemporaryDirectory() as td:
   q=Path(td)/'mutated.json';q.write_text(json.dumps(x,separators=(',',':')))
   try:run(q,a.seal)
   except ValueError as e:out.append(dict(test=name,refused=True,reason=str(e)))
   else:raise RuntimeError('mutated archive accepted '+name)
 a.out.write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
