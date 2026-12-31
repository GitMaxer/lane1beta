"""M406 actual native BPE source addresses with artificial cyclic law.
Source alias and local revocation interventions; no linguistic role claim.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA,pin
from .source_bound_harmonic_transport import observe,SourceBoundHarmonicTransport
def run(seed,assets):
    vocab=assets/'data/gpt2/vocab.json';merges=assets/'data/gpt2/merges.txt';verify(vocab,VOCAB_SHA);verify(merges,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(vocab),str(merges),seed=seed);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    rng=np.random.default_rng(seed);ids=rng.choice(enc.vocab_size,128,replace=False);tab=enc.compile_harmonic_microzones(ids);selected=[];seen=[set()for _ in range(8)]
    # Select only distinct module addresses for the artificial clean-law
    # positive; do not claim independent real lexical transformations.
    for i,b in enumerate(tab.bins):
        if any(b[m].tobytes()in seen[m]for m in range(8)):continue
        selected.append(i)
        for m in range(8):seen[m].add(b[m].tobytes())
        if len(selected)>=49:break
    assert len(selected)>=49
    shifts=rng.integers(1,256,8);mask=np.ones(8,bool)
    def row(j,mask=mask):
        i=selected[j];b=tab.bins[i];s=f'native:{int(ids[i])}';prov=sha256(repr((theta,int(ids[i]),b.tobytes())).encode()).hexdigest()
        return observe(s,s,prov,b,h.shift_bins(b,shifts),mask)
    f=[row(i)for i in range(16)];c=[row(i)for i in range(16,32)];o=SourceBoundHarmonicTransport(f,c);p=o.pin();receipts=[o.receipt(m,expected_owner=p)for m in range(8)];assert all(x is not None for x in receipts)
    exact=0
    for i in selected[32:48]:
        b=tab.bins[i];z=o.transport(b,receipts,expected_owner=p);assert o.verify(z,b,receipts,expected_owner=p)and np.array_equal(z.bins,h.shift_bins(b,shifts));exact+=8
    # Copy one exact local FIT pair into one CAL row. Other modules are
    # genuinely distinct; row name and external provenance remain different.
    b=c[0].before.copy();a=c[0].after.copy();b[0]=f[0].before[0];a[0]=f[0].after[0]
    alias=observe(c[0].source,c[0].group,c[0].provenance,b,a,mask);control=SourceBoundHarmonicTransport(f,[alias,*c[1:]]);cp=control.pin();assert control.status(0)=='alias_refused' and control.receipt(0,expected_owner=cp)is None and all(control.status(m)=='qualified'for m in range(1,8))
    # Extra real-address module-3 source, then local withdrawal.
    local_mask=np.zeros(8,bool);local_mask[3]=True;extra=row(48,local_mask);l=SourceBoundHarmonicTransport([*f,extra],c);lp=l.pin();rr=[l.receipt(m,expected_owner=lp)for m in range(8)];held=tab.bins[selected[32]];other=[rr[m]for m in range(8)if m!=3];frame=l.transport(held,other,expected_owner=lp)
    l.withdraw(extra.source,expected_owner=lp,expected_source=extra.pin());assert l.verify(frame,held,other,expected_owner=lp) and not l.verify_receipt(rr[3],expected_owner=lp)
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    return dict(seed=seed,captured=128,selected_distinct=49,transform_exact=exact,alias_refused=1,alias_unrelated_qualified=7,local_withdraw_refused=1,unaffected_receipts_exact=7,unaffected_frame_exact=True,theta_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);panels=[run(seed,a.assets)for seed in (406101,406111,406121)];print(panels)
    a.out.write_text(json.dumps(dict(complete=True,scope='actual GPT2 BPE source addresses, artificial exact shift and local source-alias/revocation controls; no real linguistic transformation or native ticks',vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
