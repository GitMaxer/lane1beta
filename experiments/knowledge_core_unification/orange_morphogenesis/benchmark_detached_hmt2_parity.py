"""M414 actual address and adaptive transform parity across two source layouts."""
from __future__ import annotations
import argparse, importlib, json
from dataclasses import asdict,replace
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.physiology import OrganismPhysiology
V='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
M='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'
def dh(x):return sha256(np.asarray(x).tobytes()).hexdigest()
def run(seed,assets,package):
    h=importlib.import_module(package+'.harmonic_microzones');a=importlib.import_module(package+'.adaptive_harmonic_morphogenesis')
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';assert sha256(v.read_bytes()).hexdigest()==V and sha256(m.read_bytes()).hexdigest()==M
    rng=np.random.default_rng(seed);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);ids=tuple(map(int,rng.choice(enc.vocab_size,4096,replace=False)))
    def fingerprint():return (dh(enc.w_proj.detach().cpu().numpy()),dh(enc.base_active_bins.detach().cpu().numpy()),dh(enc.hashed_sdr.micro_weights.detach().cpu().numpy()),enc.hashed_sdr.learn_updates,dh(torch.random.get_rng_state().numpy()))
    before=fingerprint();table=h.compile_native_tokens(enc,ids);assert before==fingerprint()
    fixed=a.HarmonicGeometry.fixed();geom=fixed.replace(0,1,7).replace(3,3,11);base=fixed.encode(table.bins);adapt=geom.encode(table.bins)
    assert np.array_equal(base,h.encode(table.bins));shifts=rng.integers(0,256,8);rotated=geom.rotate(adapt,shifts);exact=geom.encode(h.shift_bins(table.bins,shifts));assert np.allclose(rotated,exact,rtol=0,atol=1e-14)
    owner=OrganismPhysiology(16);telemetry=owner.telemetry();c=a.capture_native_chemistry(owner,(0,2,4,6,8,10,12,14),owner_id='detached-parity');assert telemetry==owner.telemetry()
    # Modelled clock fixture only, no owner step: same captured receipt and
    # deterministic per-event changes compare replay implementation bytes.
    s=a.initial_resonance(geom,c,capacity=32);rr=[];states=[]
    for i,b in enumerate(table.bins[:64],1):
        event=a.ResonanceEvent('source-'+str(i),c.tick+i,c.time_ms+i,np.full(8,a.ACTIVE),b,c.owner_id)
        chemistry=replace(c,tick=c.tick+i-1,time_ms=c.time_ms+i-1)
        s,r=a.advance_resonance(s,event,chemistry);rr.append(asdict(r));states.append(dh(s.coordinates))
    return dict(seed=seed,n=len(ids),ids=dh(np.asarray(ids,dtype='<u4')),bins=dh(table.bins),fixed=dh(base),adaptive=dh(adapt),rotation=dh(rotated),fixed_capture=dh(table.coordinates),chemistry=asdict(c),steps=rr,states=states,tail=dh(s.pair_error_bound),weights=before[:3],owner_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--package',choices=('ziwago.core','detached_hmt2'),required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[run(seed,args.assets,args.package) for seed in (414101,414111,414121)];args.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
