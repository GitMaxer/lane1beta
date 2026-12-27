"""Matched detached dense-vs-packed delay storage. No native clock or GPU claim."""
import argparse
import json
import random
import statistics
import time

import torch

from tools.probes.phase6_delay_ring import BitPackedDelayRing


class DenseRing:
    def __init__(self, zones, width, delay):
        self.zones, self.width, self.delay = zones, width, delay
        self.buffer = torch.zeros(delay+1, zones, width)
        self.ticks = [-1] * (delay+1)
        self.observed = [set() for _ in self.ticks]
        self.last = -1

    def push_tick(self, tick, rows):
        if type(tick) is not int or tick <= self.last or type(rows) is not dict:
            raise ValueError('invalid tick or rows')
        for zone, data in rows.items():
            if (type(zone) is not int or not 0 <= zone < self.zones
                    or type(data) is not torch.Tensor or data.dtype != torch.float32
                    or tuple(data.shape) != (1, self.width)):
                raise ValueError('invalid dense row')
        if rows and not bool(torch.stack([((v==0)|(v==1)).all() for v in rows.values()]).all().item()):
            raise ValueError('invalid binary data')
        slot = tick % len(self.ticks)
        new = torch.zeros_like(self.buffer[slot])
        for zone, data in rows.items():
            new[zone].copy_(data.reshape(-1))
        self.buffer[slot].copy_(new)
        self.ticks[slot] = tick; self.observed[slot] = set(rows); self.last = tick

    def read_delayed(self, now, zone, delay):
        target = now-delay
        slot = target % len(self.ticks)
        if target < max(0, self.last-self.delay) or self.ticks[slot] != target or zone not in self.observed[slot]:
            return None, False
        return self.buffer[slot, zone].clone().unsqueeze(0), True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ticks', type=int, default=128)
    p.add_argument('--repeats', type=int, default=7)
    a = p.parse_args()
    if a.ticks < 64 or a.repeats < 3: raise ValueError('need wraparound and repeated paired timing')
    torch.set_num_threads(1)
    rng=random.Random(72); g=torch.Generator().manual_seed(7)
    zones,width,delay=16,1024,63
    plan=[]
    for tick in range(a.ticks):
        ids=rng.sample(range(zones),4)
        rows={z:(torch.rand(1,width,generator=g)<.03).float() for z in ids}
        requests=[((z-offset)%zones,rng.randrange(1,delay+1)) for z in ids for offset in (1,2)]
        plan.append((tick,rows,requests))
    def new(kind): return (DenseRing if kind=='dense' else BitPackedDelayRing)(zones,width,delay)
    dense=new('dense'); packed=new('packed'); observed=0; missing=0
    for tick,rows,requests in plan:
        for zone,d in requests:
            x,seen=dense.read_delayed(tick,zone,d);y,seen2=packed.read_delayed(tick,zone,d)
            assert seen is seen2
            if seen:
                observed+=1;assert torch.equal(x,y)
            else:missing+=1;assert x is None and y is None
        dense.push_tick(tick,rows);packed.push_tick(tick,rows)
    samples={'dense':[],'packed':[]}
    for i in range(a.repeats):
        for kind in (('dense','packed') if i%2==0 else ('packed','dense')):
            obj=new(kind); start=time.perf_counter()
            for tick,rows,requests in plan:
                for zone,d in requests: obj.read_delayed(tick,zone,d)
                obj.push_tick(tick,rows)
            samples[kind].append((time.perf_counter()-start)*1e6/a.ticks)
    med={k:statistics.median(v) for k,v in samples.items()}
    print(json.dumps({'ticks':a.ticks,'observed_reads':observed,'missing_reads':missing,
        'exact':True,'payload_bytes':{'dense':dense.buffer.numel()*dense.buffer.element_size(),'packed':packed.storage_bytes},
        'median_us_per_tick':med,'samples_us_per_tick':samples,
        'scope':'detached CPU binary event storage, no native owner and no CUDA'},indent=2))
if __name__=='__main__':main()
