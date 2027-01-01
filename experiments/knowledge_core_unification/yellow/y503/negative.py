"""Actual raw archive adversarial audit mutations; no native ticks."""
import argparse,json,copy,tempfile
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack,unpack
from experiments.knowledge_core_unification.yellow.y503.audit import run

def first_active(x):
 for a in x['attempts']:
  for row in a['arms']['active']['records']:
   for z,l in enumerate(row['local_rows']):
    if l and l.get('plan') and l['plan']['extra_units']>0:return row,z,l
 raise ValueError('no actual active receipt')
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=json.loads(a.archive.read_text());out=[]
 def local_spike(x):
  r,z,l=first_active(x);v=unpack(l['native_s']).copy();v.flat[int(np.argmax(v))]=0;l['native_s']=pack(v)
 def branch_post(x):
  r,z,l=first_active(x);b=r['branch_rows'][z];v=unpack(b['branch_v']).copy();v.flat[0]+=.01;b['branch_v']=pack(v)
 def current_chem(x):
  _,_,l=first_active(x);l['actual_chem']['atp'][0]=0.
 def actual_tonic(x):
  _,_,l=first_active(x);v=unpack(l['actual_tonic_arg']).copy();v.flat[0]+=.125;l['actual_tonic_arg']=pack(v)
 def mesh(x):
  r,z,l=first_active(x);v=unpack(r['receipt']['frame']['source']).copy();v[v==z]=-1;r['receipt']['frame']['source']=pack(v)
 def field(x):
  x['attempts'][0]['arms']['active']['field']['max_error']+=.01
 def strict(x):
  x['attempts'][1]['strict_active_sham']['strict']=True
 for name,fn in [('local_spike',local_spike),('branch_post',branch_post),('current_chem',current_chem),('actual_tonic',actual_tonic),('current_mesh',mesh),('field',field),('strict',strict)]:
  x=copy.deepcopy(d);fn(x)
  with tempfile.TemporaryDirectory() as td:
   q=Path(td)/'mutated.json';q.write_text(json.dumps(x,separators=(',',':')))
   try:run(q)
   except ValueError as e:out.append(dict(test=name,refused=True,reason=str(e)))
   else:raise RuntimeError('mutated archive accepted '+name)
 a.out.write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
