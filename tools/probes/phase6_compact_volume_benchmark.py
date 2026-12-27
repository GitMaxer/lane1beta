"""CPU sparse-source owner component benchmark against exact full dense fields.

Includes gathering/expansion of source tensors, every physical reservoir and
normalization/readout to all zones. This is not a full native tick benchmark.
"""
import argparse
import json
import random
import statistics
import time

import torch

from ziwago.chemistry.volume import VolumeTransmission
from ziwago.organism.trainer_handoff import data_sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--ticks',type=int,default=64);p.add_argument('--repeats',type=int,default=7)
    a=p.parse_args()
    if a.ticks<16 or a.repeats<3:raise ValueError('bounded multi-tick paired benchmark required')
    torch.set_num_threads(1)
    rows=[]
    for nz,width,nactive in ((3,128,2),(16,1024,2),(16,1024,4),(16,1024,8)):
        rng=random.Random(72);g=torch.Generator().manual_seed(7)
        plan=[]
        for _ in range(a.ticks):
            ids=tuple(rng.sample(range(nz),nactive))
            ca=torch.rand(1,nactive,width,generator=g)*1.3
            spikes=(torch.rand(1,nactive,width,generator=g)<.03).float()
            plan.append((ids,ca,spikes))
        timings={'dense':[],'compact':[]};signatures={}
        for repeat in range(a.repeats):
            for kind in (('dense','compact') if repeat%2==0 else ('compact','dense')):
                volume=VolumeTransmission(nz*width);volume.attract_dur.fill_(200);volume.h2s.fill_(.3)
                start=time.perf_counter()
                for ids,ca,sp in plan:
                    compact=kind=='compact'; sz=nactive if compact else nz
                    ca_all=torch.zeros(1,sz,width);sp_all=torch.zeros_like(ca_all)
                    for pos,cid in enumerate(ids):
                        j=pos if compact else cid
                        ca_all[:,j]=ca[:,pos];sp_all[:,j]=sp[:,pos]
                    kw=dict(source_zones=ids,source_zone_width=width) if compact else {}
                    volume.step(ca_all.flatten(1),sp_all.flatten(1),**kw)
                    act=volume.cortical_actuator_fields(nz,width)
                timings[kind].append((time.perf_counter()-start)*1e6/a.ticks)
                digest=data_sha256((vars(volume),act))
                if kind in signatures: assert digest==signatures[kind]
                signatures[kind]=digest
        assert signatures['dense']==signatures['compact']
        med={k:statistics.median(v) for k,v in timings.items()}
        rows.append(dict(zones=nz,width=width,active=nactive,ticks=a.ticks,repeats=a.repeats,
                         exact=True,state_sha256=signatures['dense'],median_us=med,samples_us=timings,
                         speedup=med['dense']/med['compact']))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
