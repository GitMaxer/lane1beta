"""Actual marked bit positions, conservatively promoted to byte erasures."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from ..hkb.compact_hybrid import CompactPage
from ..purple_compact_walsh_jan01.benchmark import make
from .benchmark import group,outer_arm,validate
from .parity import repair

def run(seed,regime,width):
    b,s,p,_=make(seed,48,regime);ss=group(b,s,p,width,regime);page=CompactPage.capture(b,ss,width,seed,'hybrid');assert page is not None;flat=tuple(CompactPage.capture(b,(x,),256,seed,'flat')for x in ss);assert all(flat);fp=sum(len(x.payload)for x in flat);budget=max(512,max(len(page.payload),fp)//4+320);arms={'geo':outer_arm((page,),budget,1),'flat':outer_arm(flat,budget,1),'flat_equal_total':outer_arm(flat,budget+max(0,len(page.payload)-fp),1)};rows=[]
    for bits in (1,8,64,256,1024):
        for trial in range(3):
            for mode,(ds,pay,h,syms)in arms.items():
                rng=np.random.default_rng(seed+width+bits*31+trial);pos=rng.choice(len(pay)*8,min(bits,len(pay)*8),replace=False);data=bytearray(pay)
                for bit in pos:data[int(bit)//8]&=~(1<<(int(bit)%8))
                missing=tuple(sorted({int(bit)//8 for bit in pos}));t=perf_counter();status,c=repair(ds,h,bytes(data),missing,syms);ms=(perf_counter()-t)*1e3;valid=False
                if c is not None:assert c==pay;valid,_=validate(ds,c);assert valid
                rows.append(dict(mode=mode,bits=len(pos),bytes_marked=len(missing),trial=trial,status=status,exact=valid,ms=ms))
    for mode,(ds,pay,h,syms)in arms.items():
        data=bytearray(pay);data[0]^=1;status,c=repair(ds,h,bytes(data),(),syms);assert c is None;rows.append(dict(mode=mode,bits=1,bytes_marked=0,trial=-1,status=status,exact=False,ms=0.))
    return dict(seed=seed,regime=regime,width=width,rows=rows)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('bit_results.json')
    for seed,regime in ((22961,'skew'),(22963,'mixed'),(22967,'dense')):
        for width in (256,512):out.append(run(seed,regime,width));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
