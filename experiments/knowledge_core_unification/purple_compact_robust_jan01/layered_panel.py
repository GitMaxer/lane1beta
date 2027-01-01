"""Fresh matched budget layered exact-block/geometry contrast."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from ..hkb.compact_hybrid import CompactPage,FIXED,RAW,NAMES
from ..purple_compact_walsh_jan01.benchmark import make
from . import parity,structured,layered
from .benchmark import group,damage,mutated,validate,outer_arm

def run(seed,regime,width):
    b,s,p,_=make(seed,48,regime);ss=group(b,s,p,width,regime);page=CompactPage.capture(b,ss,width,seed,'hybrid',policy=FIXED)or CompactPage.capture(b,ss,width,seed,'hybrid',policy=RAW);assert page is not None;flat=tuple(CompactPage.capture(b,(x,),256,seed,'flat')for x in ss);assert all(flat);d=parity.PageDescriptor.from_page(page);payload=page.payload;budget=max(640,len(payload)//4+320);h,ap,hashes=structured.enroll(d,payload,budget);outer=outer_arm((page,),budget,1);flatarm=outer_arm(flat,budget,1);flat_equal=outer_arm(flat,budget+max(0,len(payload)-sum(len(x.payload)for x in flat)),1)
    try:lh,lap,lhash,bp=layered.enroll(d,payload,budget)
    except ValueError as exc:return dict(seed=seed,regime=regime,width=width,status='layered_metadata_refused',reason=str(exc),payload=len(payload),budget=budget)
    a=parity.unpack9(ap,h.anchor_r);la=parity.unpack9(lap,lh.anchor_r);lb=parity.unpack9(bp,sum(lh.counts));rows=[]
    for kind in ('random','burst','word','anchor'):
        for k in (16,64,128,256,512,768):
            for trial in range(3):
                rng=np.random.default_rng(seed+width+10000*('random','burst','word','anchor').index(kind)+100*k+trial);missing=tuple(sorted(map(int,rng.choice(h.prefix,min(k,h.prefix),replace=False))))if kind=='anchor'and h.prefix else damage(len(payload),rng,'burst'if kind=='anchor'else kind,k);x=mutated(payload,missing)
                for name in ('structured','layered','outer','flat','flat_equal'):
                    t=perf_counter();stats={}
                    if name=='structured':status,c=structured.repair(d,h,x,missing,a,hashes);ds=(d,);original=payload
                    elif name=='layered':status,c,stats=layered.repair(d,lh,x,missing,la,lhash,lb);ds=(d,);original=payload
                    else:
                        ds,original,hh,syms={'outer':outer,'flat':flatarm,'flat_equal':flat_equal}[name];er=missing if name=='outer'else damage(len(original),np.random.default_rng(seed+width+10000*('random','burst','word','anchor').index(kind)+100*k+trial),'burst'if kind=='anchor'else kind,len(missing));status,c=parity.repair(ds,hh,mutated(original,er),er,syms)
                    ms=(perf_counter()-t)*1e3;valid=False;fields=0
                    if c is not None:valid,fields=validate(ds,c)
                    if status=='exact_repaired':assert c==original and valid
                    rows.append(dict(mode=name,pattern=kind,k=k,missing=len(missing),trial=trial,status=status,source_qualified=valid,exact=status=='exact_repaired'and valid,fields=fields,ms=ms,stats=stats))
    for i in range(12):
        rng=np.random.default_rng(seed+width+98765+i);pos=int(rng.integers(len(payload)));status,c,_=layered.repair(d,lh,mutated(payload,(),pos),(),la,lhash,lb);assert c is None;rows.append(dict(mode='layered',pattern='unknown',status=status,source_qualified=False,exact=False,ms=0.,stats={}))
    print(seed,regime,width,[(m,sum(x['source_qualified']for x in rows if x['mode']==m))for m in ('structured','layered','outer','flat','flat_equal')],flush=True)
    return dict(seed=seed,regime=regime,width=width,status='tested',codec=NAMES[page.mode],payload=len(payload),budget=budget,layer_extra=lh.extra_bytes(),layer_blocks=lh.blocks,layer_parity=sum(lh.counts),structured_extra=h.extra_bytes(),outer_extra=outer[2].extra_bytes(),flat_payload=len(flatarm[1]),flat_extra=flatarm[2].extra_bytes(),rows=rows)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('layered_results.json')
    for seed,regime in ((22951,'skew'),(22953,'mixed'),(22957,'dense')):
        for width in (256,512):out.append(run(seed,regime,width));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
