"""Independent actual compact payload perturbations; strong packed-flat parity.
Source-free reconstruction first, exact source validation only afterward.
"""
from pathlib import Path
from time import perf_counter
from collections import Counter
import json,sys
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import record
from ..hkb.joint import factual
from ..hkb.superposition import Slot,_probe
from ..hkb.compact_hybrid import CompactPage,FIXED,RAW,NAMES,decode,_count
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_compact_walsh_jan01.benchmark import make
from . import parity,structured

WORLDS=((22931,'skew'),(22933,'mixed'),(22937,'dense'),(22941,'correlated-skew'),(22943,'correlated-mixed'),(22947,'correlated-dense'))

def group(body,states,places,width,regime):
    slots=[];facets=0;target=int(width/4*(.60 if regime.endswith('skew')else .78));ids=[w for w in states if w!='duplicate']
    for w in ids:
        k=key(w,places[w]);f=factual(body,_probe(k));s=Slot.from_facts(k,f);n=s.mask.bit_count()
        if facets+n>target and slots:break
        slots.append(s);facets+=n
    return tuple(sorted(slots,key=lambda s:s.key))

def validate(ds,payload):
    """Independent factual validation AFTER source-free candidate bytes."""
    off=0;count=0
    for d in ds:
        fields=decode(d.slots,d.width,d.seed,d.geo,d.mode,payload[off:off+d.length]);off+=d.length
        if fields is None or set(fields)!={s.key for s in d.slots}:return False,count
        for s in d.slots:
            f=factual(d.owner,_probe(s.key))
            if f.evidence.status!='observed'or Slot.from_facts(s.key,f)!=s or not _same_field(fields[s.key],f.paired):return False,count
            count+=1
    return True,count

def damage(length,rng,kind,k):
    k=min(k,length)
    if kind=='random' or kind=='bit':return tuple(sorted(map(int,rng.choice(length,k,replace=False))))
    if kind=='burst':start=int(rng.integers(length-k+1));return tuple(range(start,start+k))
    if kind=='word':
        blocks=(length+7)//8;count=min(blocks,(k+7)//8);chosen=rng.choice(blocks,count,replace=False);return tuple(sorted(i for j in chosen for i in range(int(j)*8,min(length,int(j)*8+8))))
    raise ValueError(kind)

def mutated(payload,missing,unknown=None):
    a=bytearray(payload)
    for i in missing:a[i]=0
    if unknown is not None:a[unknown]^=1
    return bytes(a)

def outer_arm(pages,budget,order):
    ds=tuple(parity.PageDescriptor.from_page(p)for p in pages);payload=b''.join(p.payload for p in pages);h,raw=parity.enroll(ds,payload,budget,order);syms=parity.unpack9(raw,sum(h.counts));return ds,payload,h,syms

def outer_panel(arms,seed):
    result={name:dict(payload=len(a[1]),extra=a[2].extra_bytes(),budget=a[2].budget,parity_symbols=sum(a[2].counts),lanes=a[2].lanes,rows=[])for name,a in arms.items()}
    for kind in ('random','burst','word','bit'):
        for k in (4,16,64,128,256,512,768):
            for trial in range(3):
                for name,(ds,payload,h,syms) in arms.items():
                    rng=np.random.default_rng(seed+10000*('random','burst','word','bit').index(kind)+100*k+trial);missing=damage(len(payload),rng,kind,k);p=syms.copy()
                    if trial==2 and len(p):p[rng.choice(len(p),max(1,len(p)//8),replace=False)]=-1
                    t=perf_counter();status,candidate=parity.repair(ds,h,mutated(payload,missing),missing,p);elapsed=(perf_counter()-t)*1e3;valid=False;fields=0
                    if candidate is not None:assert candidate==payload;valid,fields=validate(ds,candidate);assert valid
                    result[name]['rows'].append(dict(kind=kind,requested=k,missing=len(missing),parity_missing=int(np.sum(p<0)),trial=trial,status=status,exact=valid,fields=fields,ms=elapsed))
    # Unknown errors must never be repaired/admitted, even together with
    # marked erasures or corrupted sidecar symbols.
    for name,(ds,payload,h,syms) in arms.items():
        for trial in range(12):
            rng=np.random.default_rng(seed+77000+trial);missing=damage(len(payload),rng,'random',min(8,len(payload)//2))if trial%3==1 else ();live=[i for i in range(len(payload))if i not in missing];unknown=int(rng.choice(live))if trial%3!=2 else None;p=syms.copy()
            if trial%3==2 and len(p):i=int(rng.integers(len(p)));p[i]=(p[i]+1)%257
            elif trial%3==2:unknown=int(rng.choice(live))
            t=perf_counter();status,candidate=parity.repair(ds,h,mutated(payload,missing,unknown),missing,p);elapsed=(perf_counter()-t)*1e3;assert candidate is None,(name,'unknown corruption admitted');result[name]['rows'].append(dict(kind='unknown_corruption',trial=trial,missing=len(missing),status=status,exact=False,fields=0,ms=elapsed))
    return result

def structured_panel(page,flat,budget,seed):
    d=parity.PageDescriptor.from_page(page);payload=page.payload;h,ap,hashes=structured.enroll(d,payload,budget);symbols=parity.unpack9(ap,h.anchor_r);outer=outer_arm((page,),budget,1);flat_arm=outer_arm(flat,budget,1);rows=[]
    for kind in ('random','burst','word','anchor','block'):
        for k in (4,16,64,128,256,512,768):
            for trial in range(3):
                rng=np.random.default_rng(seed+10000*('random','burst','word','anchor','block').index(kind)+100*k+trial)
                if kind=='anchor':missing=tuple(sorted(map(int,rng.choice(h.prefix,min(k,h.prefix),replace=False))))if h.prefix else ()
                elif kind=='block':
                    blockbytes=h.block_words*h.word;start=h.prefix+int(rng.integers(h.blocks))*blockbytes;missing=tuple(range(start,min(len(payload),start+k)))
                else:missing=damage(len(payload),rng,kind,k)
                pp=symbols.copy()
                if trial==2 and len(pp):pp[rng.choice(len(pp),max(1,len(pp)//8),replace=False)]=-1
                t=perf_counter();status,candidate=structured.repair(d,h,mutated(payload,missing),missing,pp,hashes);elapsed=(perf_counter()-t)*1e3;valid=False;fields=0
                if candidate is not None:valid,fields=validate((d,),candidate)
                if status=='exact_repaired':assert candidate==payload and valid
                rows.append(dict(mode='structured',kind=kind,k=k,missing=len(missing),trial=trial,status=status,exact=status=='exact_repaired'and valid,source_qualified=valid,fields=fields,ms=elapsed))
                # Same actual geometric bytes, identical erasure positions and
                # same extra budget; strong flat same absolute erasure count.
                for mode,arm in (('outer',outer),('flat',flat_arm)):
                    ds,pay,hh,p=arm;er=missing if mode=='outer'else damage(len(pay),np.random.default_rng(seed+10000*('random','burst','word','anchor','block').index(kind)+100*k+trial),'burst'if kind in ('anchor','block')else kind,len(missing));p=p.copy()
                    if trial==2 and len(p):p[rng.choice(len(p),max(1,len(p)//8),replace=False)]=-1
                    t=perf_counter();st,c=parity.repair(ds,hh,mutated(pay,er),er,p);mt=(perf_counter()-t)*1e3;v=False;f=0
                    if c is not None:assert c==pay;v,f=validate(ds,c);assert v
                    rows.append(dict(mode=mode,kind=kind,k=k,missing=len(er),trial=trial,status=st,exact=v,source_qualified=v,fields=f,ms=mt))
    # Unknown corruption in an authenticated live block or ordinal prefix
    # must refuse; small quantization change is still an unmarked byte error.
    for trial in range(12):
        rng=np.random.default_rng(seed+88000+trial);i=int(rng.integers(len(payload)));missing=()if trial%2==0 else tuple(range(h.prefix,min(len(payload),h.prefix+h.block_words*h.word)))
        if i in missing:i=next(j for j in range(len(payload))if j not in missing)
        status,c=structured.repair(d,h,mutated(payload,missing,i),missing,symbols,hashes);assert c is None,(status,'unmarked structured corruption admitted');rows.append(dict(mode='structured',kind='unknown_corruption',trial=trial,status=status,source_qualified=False,exact=False,ms=0.))
    return dict(payload=len(payload),mode=NAMES[page.mode],extra=h.extra_bytes(),block_words=h.block_words,blocks=h.blocks,anchor_r=h.anchor_r,outer_extra=outer[2].extra_bytes(),flat_payload=len(flat_arm[1]),flat_extra=flat_arm[2].extra_bytes(),rows=rows)

def perturb_panel(page,budget,seed):
    d=parity.PageDescriptor.from_page(page);h,_,_=structured.enroll(d,page.payload,budget);prefix=page.payload[:h.prefix];body=page.payload[h.prefix:];signal=structured.numeric_words(d,h,prefix,body);rows=[]
    # Declared measurement model only: no authenticated transport repair;
    # these proposals are never installed. Source validates afterward.
    for bits in (30,28,26,24,20):
        step=2.**(-bits)
        for fraction in (0.,.125,.25,.5):
            for trial in range(3):
                rng=np.random.default_rng(seed+bits*100+int(fraction*1000)+trial);observed=np.rint((signal+rng.uniform(-step/2,step/2,len(signal)))/step)*step;live=np.ones(len(signal),dtype=bool)
                if fraction:live[rng.choice(len(signal),int(fraction*len(signal)),replace=False)]=False
                t=perf_counter();pred=structured.geometry_predict(d,observed,live,declared_residual=max(1e-8,2*step));status='interference';valid=False;fields=0
                if pred is not None:
                    packed=structured.pack_words(d,h,pred)
                    if packed is not None:valid,fields=validate((d,),prefix+packed);status='source_qualified_proposal'if valid else'source_refused'
                rows.append(dict(bits=bits,fraction=fraction,trial=trial,status=status,source_qualified=valid,fields=fields,ms=(perf_counter()-t)*1e3,max_noise=float(np.max(np.abs(observed-signal)))))
    return rows

def correlated(seed,regime):
    rng=np.random.default_rng(seed);ids=[f'datum-{i:04}'for i in range(48)];body=KnowledgeBody('robust-correlated-'+regime,ids+['sensor'],{'sense':('agent','patient')},deep_limit=4096);states={};places={}
    for i,w in enumerate(ids):
        count=(1,1,2,2,3,4)[i%6]if regime.endswith('skew')else(1,3,7,9,13,16)[i%6]if regime.endswith('mixed')else(8,16,24,40,56,64)[i%6];state={int(j):tuple(map(float,np.eye(3)[(i+j)%3]))for j in rng.choice(64,count,replace=False)};place=('lab',f'context-{i//6}',7);record(body,'obs-'+w,w,state,place=place);states[w]=state;places[w]=place
    return body,states,places,{}

def run(seed,regime,width):
    b,states,places,_=(correlated(seed,regime)if regime.startswith('correlated')else make(seed,48,regime));ss=group(b,states,places,width,regime);flat=tuple(CompactPage.capture(b,(s,),256,seed,'flat')for s in ss);assert all(flat)
    pages={geo:CompactPage.capture(b,ss,width,seed,geo)for geo in ('hybrid','bound')};pages={g:p for g,p in pages.items()if p is not None};assert pages
    budget=max(512,max([sum(len(p.payload)for p in flat),*[len(p.payload)for p in pages.values()]])//4+320);arms={}
    for geo,page in pages.items():
        arms[geo+'_striped']=outer_arm((page,),budget,1);arms[geo+'_contiguous']=outer_arm((page,),budget,0)
    arms['flat_striped']=outer_arm(flat,budget,1);arms['flat_contiguous']=outer_arm(flat,budget,0)
    # Strong additional flat control: spend every saved base-payload byte
    # on parity, up to equal total carrier payload+redundancy cap.
    flat_payload=sum(len(p.payload)for p in flat);max_geo=max(len(p.payload)for p in pages.values());arms['flat_equal_total']=outer_arm(flat,budget+max(0,max_geo-flat_payload),1)
    outer=outer_panel(arms,seed+width);structured_results={};perturb={}
    for geo in pages:
        rp=CompactPage.capture(b,ss,width,seed,geo,policy=FIXED)or CompactPage.capture(b,ss,width,seed,geo,policy=RAW)
        if rp is None:continue
        sb=max(640,len(rp.payload)//4+320);structured_results[geo]=structured_panel(rp,flat,sb,seed+width+600);perturb[geo]=perturb_panel(rp,sb,seed+width+900)
    print(seed,regime,width,len(ss),sum(s.mask.bit_count()for s in ss),{g:(NAMES[p.mode],len(p.payload))for g,p in pages.items()},[(m,sum(x['exact']for x in r['rows']))for m,r in outer.items()],flush=True)
    return dict(seed=seed,regime=regime,width=width,slots=len(ss),facets=sum(s.mask.bit_count()for s in ss),budget=budget,adaptive={g:dict(mode=NAMES[p.mode],payload=len(p.payload),seekable=structured.seekable(parity.PageDescriptor.from_page(p),p.payload)is not None)for g,p in pages.items()},outer=outer,structured=structured_results,perturb=perturb)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('held_final.json')
    for seed,regime in WORLDS:
        for width in (256,512):out.append(run(seed,regime,width));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
