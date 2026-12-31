"""M158 shared source-owned multiresolution M.
One 1024D projection made of four independent 256D blocks. Every width
uses prefix of same count geometry and same source receipts. Blockwise
word normalization ensures prefix direction retained in phrase bundle.
Independent narrow owner verifies exact full prefix before/after swap.
"""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_corpus_hdc_geometry import source,codes,evaluate,WIKI_SHA,SIM_SHA,WIKI_URL,WORD
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .corpus_context_bank import Packet,PackedPacket,ContextBank
from .compositional_context_authority import ContextComposer
from .benchmark_corpus_physical_cue_transfer import STOP
from .benchmark_compositional_context_authority import physical,policy,audit
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD
from .benchmark_wisdm_physical_views import read_cache
from .wisdm_sensor_geometry import WISDM_SHA

def run(assets,max_width):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));native=Native(assets,148101)
    keys=np.asarray([feature(native.views(tuple(native.ids(w))),'position_map') for w in vocab],dtype=np.float64)
    fit=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[:314]]
    support=[PackedPacket.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[314:-16]]
    new=PackedPacket.observe(f'{WIKI_SHA}:article:{int(per[-16])}',encoded[int(per[-16])]);old=max(support,key=lambda p:(sum(len(x) for x in p.rows),p.source))
    # Nested blocks use constant per-block sparsity, rather than conflating
    # a larger width with different 8-nonzero context code semantics.
    widths=tuple(range(256,max_width+1,256)) if max_width==512 else (256,512,1024)
    proj=np.concatenate([codes(n,256,s) for s in (147256,158512,158768,1581024)[:max_width//256]],axis=1)
    opts=dict(radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5)
    t=perf_counter();bank=ContextBank(keys,proj,fit,support,**opts);build=perf_counter()-t;arrays=bank.logical_arrays();p=bank.pin()
    # Independent prefix owners, never simultaneously retained. Exact
    # numerical prefix hash, source count state and proof parity.
    parity={};separate_arrays={}
    for width in widths[:-1]:
        t=perf_counter();ref=ContextBank(keys,proj[:,:width],fit,support,**opts);dt=perf_counter()-t
        d0=bank.diagnostic_state();d1=ref.diagnostic_state();assert d0[:3]==d1[:3] and d0[4]==d1[4] and bank.diagnostic_prefix(width)==d1[3]
        parity[str(width)]=dict(before_exact=True,build_seconds=dt);separate_arrays[str(width)]=ref.logical_arrays();del ref
    separate_arrays[str(max_width)]=arrays
    f=np.zeros(n,dtype=np.int64)
    for packet in fit:
        for row in packet.rows:
            v=np.asarray(row);v=v[v>=0];f+=np.bincount(v,minlength=n)
    weights=np.clip(np.log1p(1000/np.maximum(f,1)),.5,4.)
    comp={w:ContextComposer(bank,weights,width=w,block_size=256,prepared=True) for w in widths}
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD))
    cues={q:tuple(np.asarray(feature(native.views(tuple(native.ids(w))),'position_map')) for w in WORD.findall(q.lower()) if w not in STOP) for q in phrases}
    native64={q:np.asarray(feature(native.views(tuple(native.ids(q))),'position_map')) for q in phrases}
    phrase_checks=0;maxerr=0.
    for q in phrases:
        zs={w:comp[w].compose(cues[q],expected_pin=p) for w in comp};big=zs[max_width]
        if big is None:continue
        for w in widths[:-1]:
            z=zs[w]
            if z is None:continue
            prefix=big[1][:w]
            if np.linalg.norm(prefix)<=1e-12:continue
            assert z[0].word_receipts==big[0].word_receipts
            maxerr=max(maxerr,float(np.max(abs(z[1]-prefix/np.linalg.norm(prefix)))));phrase_checks+=1
    cache,users=read_cache(assets/'wisdm'/'views.npz');prepared=[];panels=[]
    for seed in (128101,128111,128121):
        variants={};counts0={}
        for w in comp:
            au,da,cal,held,obs,teacher=physical(seed,cache,users,comp[w],cues,native64);pol=policy(au,cues);out,ood,live=audit(au,da,held,cues,pol);idx={id(r):i for i,r in enumerate(held)};joint={idx[id(r)] for r,_,_,_ in live}
            variants[w]=(au,da,held,pol,live,joint);counts0[str(w)]=dict(metrics=out,ood=ood,policy=pol)
        # Adaptive admission from existing shared M. Logical unique prefix
        # and attempted coordinates both reported; no performance claim.
        adaptive={}
        for i,row in enumerate(variants[256][2]):
            z=adaptive.setdefault(row['name'],dict(total=0,joint=0,attempted_coordinates=0,unique_prefix_coordinates=0,chosen={str(w):0 for w in widths},refused=0))
            z['total']+=1;admitted=False;seen_width=0
            for w in comp:
                au,da,held,pol,live,joint=variants[w];h=held[i];assert h['phrase']==row['phrase'] and np.array_equal(h['x'],row['x'])
                if da.admit(h['x'],h['y'],expected_pin=da.pin()) is None:break
                z['attempted_coordinates']+=w;seen_width=w
                if i in joint:z['joint']+=1;z['chosen'][str(w)]+=1;admitted=True;break
            z['unique_prefix_coordinates']+=seen_width;z['refused']+=int(not admitted)
        panels.append(dict(seed=seed,variants=counts0,adaptive=adaptive));prepared.append(variants);print(seed,adaptive,flush=True)
    # One physical/source swap updates every width simultaneously.
    bank.replace(old.source,new,expected_pin=p,expected_old=old.pin);q=bank.pin()
    after=[x for x in support if x.source!=old.source]+[new]
    for width in widths[:-1]:
        ref=ContextBank(keys,proj[:,:width],fit,after,**opts)
        assert bank.diagnostic_prefix(width)==ref.diagnostic_state()[3];parity[str(width)]['after_exact']=True;del ref
    for panel,variants in zip(panels,prepared):
        post={}
        for w,(au,da,held,pol,live,joint) in variants.items():
            for row,c,r,f0 in live:assert au.qualify(c,row['word_cues'],r,row['x'],row['y'],expected_pin=c.pin) is None
            au.refresh(expected_pin=au.pin());metrics,ood,live2=audit(au,da,held,cues,pol)
            post[str(w)]=dict(metrics=metrics,ood=ood,stale_rejected=len(live),shared_source_pin=au.pin().context==q)
        panel['after_swap']=post
    assert native.pins()==native.initial
    return dict(scope='one current corpus M with exact nested prefixes, full source proof parity, adaptive physical corroboration and logical array storage',max_width=max_width,sources=[WIKI_URL,'https://doi.org/10.24432/C5HK59'],wiki_sha=WIKI_SHA,wisdm_sha=WISDM_SHA,assets=ASSETS,vocabulary=n,build_seconds=build,shared_arrays=arrays,separate_arrays=separate_arrays,independent_prefix_parity=parity,phrase_prefix_checks=phrase_checks,phrase_prefix_max_error=maxerr,panels=panels,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-width',type=int,choices=(512,1024),default=512);a=p.parse_args();z=run(a.assets,a.max_width);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
