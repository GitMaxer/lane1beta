"""Reproduce the Wave40 synthetic archive benchmark, CPU only."""
from __future__ import annotations

import hashlib
import json
import time
import numpy as np
from .binary_event_codec import encode, decode, _HEADER, _RECORD


def run():
    rng=np.random.default_rng(42)
    t,z,b,p=512,16,1,1024
    shape=(t,z,b,p);n=z*b*p
    anchor=hashlib.sha256(b'isolated research fixture only').digest()
    rows=[]
    for rate in [.01,.1,.25]:
        for rho in [0.,.5,.8,.95]:
            events=np.zeros(shape,dtype=bool)
            events[0]=rng.random(shape[1:])<rate
            for i in range(1,t):
                retain=rng.random(shape[1:])<rho
                events[i]=np.where(retain,events[i-1],rng.random(shape[1:])<rate)
            observed=np.ones((t,z),dtype=bool)
            enc_ms=[];dec_ms=[]
            for rep in range(7):
                q=time.perf_counter()
                blob=encode(events,observed,start_tick=50,source_anchor=anchor)
                r=time.perf_counter()
                got,obs,rec=decode(blob,source_anchor=anchor,start_tick=50)
                s=time.perf_counter()
                if not np.array_equal(got,events) or not np.array_equal(obs,observed):
                    raise RuntimeError('codec roundtrip changed events or observed mask')
                if rep>=2:
                    enc_ms.append((r-q)*1000);dec_ms.append((s-r)*1000)
            base=_HEADER.size+32+t*((n+7)//8+(z+7)//8+_RECORD.size)
            rows.append(dict(rate=rate,rho=rho,payload_bytes=len(blob),
                             absolute_bitset_archive_bytes=base,bitset_ratio=base/len(blob),
                             dense_bool_ratio=events.nbytes/len(blob),modes=rec['modes'],
                             enc_median_ms=float(np.median(enc_ms)),dec_median_ms=float(np.median(dec_ms))))
    return dict(shape=shape,rows=rows)


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
