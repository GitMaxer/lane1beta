"""Drop declared simplex coordinate from previously actually measured positive
field and reconstruct it algebraically. Detached numeric diagnostic only;
never claim these derived coordinates were physically re-read or shorter
actual native carrier executed.
"""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from .simplex import build,reconstruct

def main():
 p=argparse.ArgumentParser();p.add_argument('--y487',type=Path,required=True);p.add_argument('--y494',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[];manifest={}
 for stage,directory,seeds in [('Y487',a.y487,(27941,27943,27947)),('Y494',a.y494,(27971,27973,27977))]:
  for seed in seeds:
   f=directory/f'{seed}.json';raw=f.read_bytes();doc=json.loads(raw);manifest[f'{stage}/{seed}']=hashlib.sha256(raw).hexdigest();assert doc['status']=='complete';w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);ks=[x['k'] for x in doc['codecs']]
   for rec in doc['attempts']:
    q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f"held-{rec['source']}",'patient'));packet=q.validate(m);assert packet.h_sha==rec['field_sha'] and packet.source_pin==rec['source_pin'];p=build(q,m);positive=tuple(map(int,np.flatnonzero(packet.h().ravel()>0)));old=[sum(i//128==z for i in positive) for z in range(2)];new=[sum(i//128==z for i in p.measured) for z in range(2)];ob=sum(math.ceil(v/k) for v,k in zip(old,ks));nb=sum(math.ceil(v/k) for v,k in zip(new,ks));cases=[('fixed',rec['arms']['correct'])] if stage=='Y487' else [(mode,r['arms']['correct']) for mode,r in rec['policies'].items()]
    for mode,c in cases:
     rr=dict(stage=stage,seed=seed,source=rec['source'],policy=mode,field_sha=packet.h_sha,source_pin=packet.source_pin,positive=len(positive),measured=len(p.measured),derived=len(p.derived),zeros=len(p.zeros),old_batches=ob,new_batches=nb,actual_status=c['field']['status'],new_status='not_observed')
     if c['field']['status']=='qualified_support_assisted':
      v=np.asarray(c['field']['values']).ravel();assert np.max(abs(v-packet.h().ravel()))<=1e-4;obs=reconstruct(p,q,m,PacketPin.capture(q,m),p.measured,v[list(p.measured)],physical_source_sha=c['chain'],scope='archived_numeric_diagnostic');rr.update(new_status=obs.status,old_error=c['field']['max_error'],new_error=obs.max_error)
     rows.append(rr)
   del doc,raw
 summary={}
 for stage in ('Y487','Y494'):
  r=[v for v in rows if v['stage']==stage];g=[v for v in r if v['actual_status']=='qualified_support_assisted'];summary[stage]=dict(attempts=len(r),actual_qualified=len(g),algebraic_reconstruction_pass=sum(v['new_status']=='archived_numeric_diagnostic' for v in g),old_positive=sum(v['positive'] for v in r),planned_measured=sum(v['measured'] for v in r),planned_batch_reduction=sum(v['old_batches']-v['new_batches'] for v in r),old_batches=sum(v['old_batches'] for v in r),new_batches=sum(v['new_batches'] for v in r),max_reconstructed_error=max((v['new_error'] for v in g if v.get('new_error') is not None),default=None))
 result=dict(raw_manifest=manifest,summary=summary,records=rows,scope='archived numerical reconstruction using physically measured retained subset, no new native delivery, all batch savings prospective only');a.out.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n');print(summary)
if __name__=='__main__':main()
