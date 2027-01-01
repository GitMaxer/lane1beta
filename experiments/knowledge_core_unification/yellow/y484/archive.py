"""Actual archived Y471 physical event/branch descriptors + current HKB support.
Detached plan only, no native delivery. Empty support no fabricated branch.
"""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
from .flex import Column,plan
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y471.capture import FIT,CAL,HELD
from experiments.knowledge_core_unification.yellow.y478.support_lane import coords
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket

def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('out',type=Path);a=p.parse_args();rows=[];raw={}
 for s in FIT+CAL+HELD:
  f=a.directory/f'{s}.json';b=f.read_bytes();d=json.loads(b);assert d['status']=='complete';raw[str(s)]=hashlib.sha256(b).hexdigest();w=world(s+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=s)
  for r in d['rows']:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f"held-{r['index']}",'patient'));p=q.validate(m);assert p.h_sha==r['field_sha'] and p.source_pin==r['source'];pos=coords(q,m);rec=dict(seed=s,cohort=d['cohort'],index=r['index'],source_pin=p.source_pin,positive_counts=list(map(len,pos)),empty_column=not all(pos),structural_map_available=bool(d['codecs']),horizon=None,reason=None)
   if d['codecs']:
    cs=tuple(Column(pos[z],tuple(range(c['k'])) if pos[z] else (),tuple(c['electrodes']) if pos[z] else (),tuple(c['gains']) if pos[z] else (),c['width'],c['k'],c['map_sha']) for z,c in enumerate(d['codecs']));op=opportunities(r['frames'])
    for h in (8,16,24):
     x=op[:h];o=np.zeros_like(x)
     for z,c in enumerate(cs):
      if not c.positions:continue
      need=math.ceil(len(c.positions)/len(c.actual_branches));idx=np.flatnonzero(x[:,z].any(1))[:need];o[idx,z]=x[idx,z]
     try:mp=plan(cs,o);assert sum(map(len,mp.assignments))==sum(map(len,pos)) and all((not pos[z])==(len(mp.assignments[z])==0) for z in range(2));rec.update(horizon=h,map_sha=mp.digest,assigned=sum(map(len,mp.assignments)));break
     except ValueError as ex:rec['reason']=str(ex)
   else:rec['reason']='strict original branch map unavailable; no actual sparse tree pin archived'
   rows.append(rec)
 empty=[r for r in rows if r['empty_column']];result=dict(raw_manifest=raw,records=rows,summary=dict(cases=len(rows),empty=len(empty),empty_with_original_map=sum(r['structural_map_available'] for r in empty),empty_admitted=sum(r['horizon'] is not None for r in empty),all_admitted=sum(r['horizon'] is not None for r in rows),admitted8=sum(r['horizon']==8 for r in rows),admitted16=sum(r['horizon']==16 for r in rows),admitted24=sum(r['horizon']==24 for r in rows)),scope='actual archived current event and branch descriptors, detached positive-only geometry, no field transmission or native response');a.out.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n');print(result['summary'])
if __name__=='__main__':main()
