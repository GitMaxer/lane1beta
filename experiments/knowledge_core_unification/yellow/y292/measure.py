"""Audit fresh Y287 physical envelopes, including all refused phase rows."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y287.receipts import paired
from .envelope import decompose,replay

def run(d):
    _,checks=paired(d);c=d['capture'];rec=c['recurrent'];targets=np.asarray(rec['targets']);weights=decode(rec['weights']);initial=decode(rec['initial']);base=rec['base_retention']
    v=dict(seed=c['seed'],ticks=0,coords=0,bitwise=0,zonal=0,suppressed_unknown=0,saturated=0,ties_wthin_tolerance=0,one_step_max=0.,full_max=0.,full_pass=True,raw_empty=0,gate_empty_carry=0)
    for row in c['rows']:
        a=decode(row['raw']);p=initial;env=[];chem=[]
        for i,r in enumerate(row['physiology']):
            ch=r['chemistry'];ach=.5 if ch is None else float(ch['global_state'].get('ach',.5));z,q=decompose(a[i],r['source_map'],p,targets,weights,base,ach)
            env.append(z);chem.append(ach);p=a[i];v['ticks']+=1;v['coords']+=128
            for k in ('zonal','suppressed_unknown','saturated','ties_wthin_tolerance'):v[k]+=q[k]
            v['one_step_max']=max(v['one_step_max'],q['error']);v['raw_empty']+=int(not np.any(a[i]));v['gate_empty_carry']+=int(r['zonal']==0 and np.any(a[i]))
        full=replay(initial,env,targets,weights,base,chem);error=float(np.max(abs(full-a)));v['full_max']=max(v['full_max'],error);v['bitwise']+=int(np.sum(full.view('<u4')==a.view('<u4')));v['full_pass']&=bool(error<=2e-6)
    assert v['ticks']==c['physical_ticks'] and v['coords']==v['zonal']+v['suppressed_unknown']
    return v

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(x.read_text())) for x in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
