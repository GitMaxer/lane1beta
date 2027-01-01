"""Re-evaluate source-free maps on Y431's archived native pins + actual HKB.
No physical ticks or component replay; independent configured x-input study.
"""
import argparse,json
from pathlib import Path
from fractions import Fraction
import numpy as np
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.hkb.bound_world import world, HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
if __package__:
 from .minimax_schedule import plan,schedule,inverse,vertex_peak_ratio,PacketPin
else:
 from minimax_schedule import plan,schedule,inverse,vertex_peak_ratio,PacketPin

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 archive=json.loads(a.archive.read_text());owners=archive['owners'] if isinstance(archive,dict) else archive;res=[]
 for owner in owners:
  seed=owner['seed'];codecs=tuple(BranchCodec(tuple(c['positions']),tuple(c['electrodes']),tuple(c['gains']),c['width'],c['k'],c['map_sha']) for c in owner['codecs'])
  op=np.ones((3,2,7),dtype=bool)
  maps={mode:plan(codecs,op,support_version='Y431-bound-world8-facets-v1',method=mode,min_active_facets=4 if mode=='facet' else 0) for mode in ('row','minimax','facet')}
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);records=[]
  for s in sorted(w.states):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',s,'patient'));field=q.packet.h().reshape(2,128);before=q.packet.payload
   result={};pin=PacketPin.capture(q,m)
   for mode,mp in maps.items():
    ds,scale=schedule(mp,q,m,pin=pin,dose=.9,actual_opportunities=op)
    sham,sham_scale=schedule(mp,q,m,pin=pin,dose=.9,actual_opportunities=op,mode='sham')
    recv=inverse(mp,ds,scale);wrong=inverse(mp,sham,sham_scale)
    masses=sum((d.sum(axis=1) for d in ds));sham_masses=sum((d.sum(axis=1) for d in sham))
    np.testing.assert_allclose(masses,sham_masses,rtol=0,atol=2e-16)
    assert np.max(abs(recv-field))<1e-14 and np.array_equal(recv>0,field>0) and q.packet.payload==before and q.validate(m)==q.packet
    fp32=tuple(d.astype('f4') for d in ds);roundtrip=inverse(mp,fp32,scale)
    assert np.array_equal(roundtrip>0,field>0)
    result[mode]=dict(peak=float(masses.max()),tick_masses=masses.tolist(),mass=float(masses.sum()),sha=mp.map_sha,exact=float(np.max(abs(recv-field))),fp32=float(np.max(abs(roundtrip-field))),sham_rmse=float(np.sqrt(np.mean((wrong-field)**2))),sham_matches=bool(np.array_equal(wrong,recv)))
   records.append(dict(source=s,pin=q.packet.source_pin,field_sha=q.packet.h_sha,arms=result))
  summary={}
  for mode,mp in maps.items():
   r=[x['arms'][mode] for x in records];ratio,n=vertex_peak_ratio(mp,4)
   summary[mode]=dict(map_sha=mp.map_sha,counts=mp.counts,search_count_pairs=mp.searched_counts,peak_raw_envelope=float(Fraction(*mp.peak_raw_bound)),total_raw_envelope=float(Fraction(*mp.total_raw_bound)),max_actual_tick=float(max(x['peak'] for x in r)),mean_actual_tick=float(np.mean([x['peak'] for x in r])),max_fp64_recovery=float(max(x['exact'] for x in r)),max_fp32_recovery=float(max(x['fp32'] for x in r)),min_sham_rmse=float(min(x['sham_rmse'] for x in r)),max_simplex_vertex_peak_ratio=ratio,vertices=n)
  print(seed,summary,flush=True);res.append(dict(seed=seed,native_map_pins=[c.map_sha for c in codecs],summary=summary,records=records))
 a.out.write_text(json.dumps(res,allow_nan=False,indent=2))
if __name__=='__main__':main()
