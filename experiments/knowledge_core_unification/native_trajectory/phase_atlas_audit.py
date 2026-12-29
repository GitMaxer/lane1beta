from pathlib import Path
import argparse,json,hashlib
from blue_archive import load,PINS
from phase_atlas import audit
p=argparse.ArgumentParser();p.add_argument('--blue-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out={}
for mode in PINS:
 e,source=load(a.blue_root,mode);groups=sorted({x.group for x in e});by=lambda t,g=None:tuple(x for x in e if x.template==t and (g is None or x.group==g));out[mode]={'source':source,'wrapper':audit(by(0),by(1),by(2))}
 for i,g in enumerate(groups):out[mode]['entity_fold'+str(i)]=audit(by(0,g),by(1,g),by(2,groups[1-i]))
with a.out.open('x')as f:json.dump(out,f,indent=2,sort_keys=True);f.write('\n')
for m,rows in out.items():
 for name,r in rows.items():
  if name=='source':continue
  print(m,name,'admitted',r['admitted'],'held rollout',[(x,round(v['roll'],6))for x,v in r['held_shadow'].items()])
