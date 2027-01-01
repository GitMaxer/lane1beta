"""Archived actual Y470 source-free event-prefix feasibility; no native delivery.
Current q support exactly pinned; branch maps from independently audited raw.
"""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,schedule,PacketPin,inverse
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y459.capture import fixture
from .support_lane import coords

def try_prefix(codecs,op,method):
 for length in (8,16,24):
  p=op[:length];limit=np.zeros_like(p)
  for z,c in enumerate(codecs):
   needed=math.ceil(len(c.positions)/c.k);idx=np.flatnonzero(p[:,z].any(1))[:needed];limit[idx,z]=p[idx,z]
  try:return length,plan(codecs,limit,support_version='Y478-archived-actual-prefix',method=method,min_active_facets=4 if method=='facet' else 0)
  except ValueError:pass
 return None,None

def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('out',type=Path);a=p.parse_args();rows=[]
 for seed in (27561,27563,27567):
  f=a.directory/f'{seed}.json';raw=f.read_bytes();x=json.loads(raw);w,m,src,_,_=fixture(seed);base=tuple(BranchCodec(tuple(c['positions']),tuple(c['electrodes']),tuple(c['gains']),c['width'],c['k'],c['map_sha']) for c in x['codecs']);op=opportunities(x['anchor']['run']['frames']);full,_=try_prefix(base,op,'facet')
  r=dict(seed=seed,raw_sha=hashlib.sha256(raw).hexdigest(),full=full,records=[])
  for s in src:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',s['id'],'patient'));packet=q.validate(m);before=packet.payload;positive=coords(q,m);cs=tuple(BranchCodec(pos,c.electrodes,c.gains,c.width,c.k,c.map_sha) for pos,c in zip(positive,base,strict=True));h,mp=try_prefix(cs,op,'minimax');rec=dict(source=s['id'],phase=s['phase'],source_pin=packet.source_pin,field_sha=packet.h_sha,positive=positive,horizon=h,full=full,required_positive=sum(map(len,positive)),structural_zero_count=256-sum(map(len,positive)))
   if mp is not None:
    ds,scale=schedule(mp,q,m,pin=PacketPin.capture(q,m),dose=.9,actual_opportunities=np.asarray(mp.opportunities));err=float(np.max(abs(inverse(mp,ds,scale)-packet.h().reshape(2,128))));assert err<1e-14 and q.validate(m).payload==before;rec.update(map_sha=mp.map_sha,configured_inverse_error=err,planned_slots=sum(map(len,mp.assignments)))
   r['records'].append(rec)
  rows.append(r)
 a.out.write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n');print(rows)
if __name__=='__main__':main()
