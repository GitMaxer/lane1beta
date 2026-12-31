"""M156 source-qualified larger corpus and adaptive HDC dimension.
Same native64 key geometry, fixed FIT prior/weights, independent textual
article source packets, same physical observations. Candidate policies
fit only CAL negatives; minimal global dimension selected on independent
CAL joint access; adaptive try 256 then 512 then 1024 only if current
independently witnessed physical pair fails corroboration.
"""
import argparse,json,gc
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_corpus_hdc_geometry import source,codes,WIKI_SHA,WIKI_URL,WORD
from .benchmark_corpus_scale_ppmi import stream,W103_SHA,W103_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .corpus_context_bank import Packet,PackedPacket,ContextBank
from .compositional_context_authority import ContextComposer
from .benchmark_corpus_physical_cue_transfer import STOP
from .benchmark_compositional_context_authority import physical,policy,audit
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD
from .benchmark_wisdm_physical_views import read_cache
from .wisdm_sensor_geometry import WISDM_SHA

def run_mode(assets,mode,budget):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));native=Native(assets,148101)
    keys=np.asarray([feature(native.views(tuple(native.ids(w))),'position_map') for w in vocab],dtype=np.float64)
    fit=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[:314]]
    small=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[314:-16]]
    # Same 10M complete article window as M154; current source evidence
    # stored as real packet ids and token coordinates, not synthetic fields.
    path=assets/'wikitext103'/'train0.parquet';assert sha256(path.read_bytes()).hexdigest()==W103_SHA
    exclude={tuple(d[0]) for d in docs if d};large=[];tokens=0
    for title,doc,_ in stream(path,exclude):
        if mode=='small256':break
        enc=[np.asarray([ix.get(w,-1) for w in row],dtype=np.int32) for row in doc];tokens+=sum(map(len,enc));sp=sha256(repr(title).encode()).hexdigest();large.append(PackedPacket.observe(f'{W103_SHA}:article:{sp}',enc))
        if tokens>=budget:break
    f=np.zeros(n,dtype=np.int64)
    for p in fit:
        for row in p.rows:
            v=np.asarray(row);v=v[v>=0];f+=np.bincount(v,minlength=n)
    weights=np.clip(np.log1p(1000/np.maximum(f,1)),.5,4.)
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD))
    cues={q:tuple(np.asarray(feature(native.views(tuple(native.ids(w))),'position_map')) for w in WORD.findall(q.lower()) if w not in STOP) for q in phrases}
    native64={q:np.asarray(feature(native.views(tuple(native.ids(q))),'position_map')) for q in phrases}
    cache,users=read_cache(assets/'wisdm'/'views.npz');builds={};stored={};seeds=(128101,128111,128121)
    for mode,width,support in [(mode,256 if mode=='small256' else int(mode.removeprefix('large')),small if mode=='small256' else large)]:
        t=perf_counter();bank=ContextBank(keys,codes(n,width,147000+width),fit,support,radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);comp=ContextComposer(bank,weights);builds[mode]=perf_counter()-t;print(mode,'build seconds',builds[mode],flush=True)
        for seed in seeds:
            au,da,cal,held,obs,teacher=physical(seed,cache,users,comp,cues,native64);pol=policy(au,cues);out,ood,live=audit(au,da,held,cues,pol)
            count=0;wrong=0
            for phrase,x,y in cal:
                r=da.admit(x,y,expected_pin=da.pin());q=au.query(cues[phrase],expected_pin=au.pin(),**pol) if pol is not None else None
                if r is not None and q is not None:
                    if au.qualify(q,cues[phrase],r,x,y,expected_pin=au.pin()) is not None:count+=1
                    else:wrong+=1
            index={id(row):i for i,row in enumerate(held)};joint={index[id(row)] for row,_,_,_ in live}
            # Store only results, exact pair identity hashes and current
            # physical witness status. Never retain four corpus owners.
            meta=[(row['name'],row['phrase'],sha256(np.ascontiguousarray(row['x']).tobytes()+np.ascontiguousarray(row['y']).tobytes()).hexdigest(),da.admit(row['x'],row['y'],expected_pin=da.pin()) is not None) for row in held]
            stored[seed,mode]=dict(metrics=out,ood=ood,policy=pol,cal=dict(joint=count,wrong_candidate=wrong),joint=joint,meta=meta)
        del au,da,cal,held,obs,teacher,live,bank,comp
        gc.collect()
    assert native.pins()==native.initial
    return dict(mode=mode,vocabulary=n,large_tokens=tokens,large_articles=len(large),small_articles=len(small),build_seconds=builds[mode],seeds={str(seed):dict(stored[seed,mode],joint=sorted(stored[seed,mode]['joint'])) for seed in seeds})

def combine(parts):
    modes=('small256','large256','large512','large1024');by={p['mode']:p for p in parts};assert set(by)==set(modes)
    assert len({(by[m]['large_tokens'],by[m]['large_articles']) for m in modes[1:]})==1
    panels=[];widths=modes[1:]
    for seed in ('128101','128111','128121'):
        variants={m:by[m]['seeds'][seed] for m in modes};auditrows={m:{k:z[k] for k in ('metrics','ood','policy')} for m,z in variants.items()};calresults={m:z['cal'] for m,z in variants.items()}
        best=max(calresults[m]['joint'] for m in widths);chosen=next(m for m in widths if calresults[m]['joint']>=.95*best)
        counts0={};h0=variants['large256']['meta'];joint={m:set(z['joint']) for m,z in variants.items()}
        for i,row in enumerate(h0):
            stats=counts0.setdefault(row[0],dict(total=0,joint=0,attempted_coordinates=0,selected={'large256':0,'large512':0,'large1024':0},refused=0))
            stats['total']+=1;got=False
            for m in widths:
                z=variants[m];assert z['meta'][i]==row
                if not row[3]:break
                stats['attempted_coordinates']+=int(m.removeprefix('large'))
                if i in joint[m]:stats['joint']+=1;stats['selected'][m]+=1;got=True;break
            stats['refused']+=int(not got)
        panels.append(dict(seed=int(seed),variants=auditrows,cal=calresults,cal_chosen=chosen,adaptive=counts0));print(seed,chosen,counts0,flush=True)
    return dict(scope='source-packet larger corpus M real cue transfer, prospective CAL minimal global width and independent physical witness adaptive width, logical coordinates only; isolated process per width',sources=[WIKI_URL,W103_URL,'https://doi.org/10.24432/C5HK59'],wiki2_sha=WIKI_SHA,wiki103_shard_sha=W103_SHA,wisdm_sha=WISDM_SHA,assets=ASSETS,vocabulary=by['large256']['vocabulary'],large_tokens=by['large256']['large_tokens'],large_articles=by['large256']['large_articles'],small_articles=by['small256']['small_articles'],build_seconds={m:by[m]['build_seconds'] for m in modes},panels=panels,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('small256','large256','large512','large1024'));p.add_argument('--budget',type=int,default=5_000_000);p.add_argument('--combine',type=Path,nargs=4);a=p.parse_args()
    if a.combine:z=combine([json.loads(x.read_text()) for x in a.combine])
    elif a.mode and a.assets:z=run_mode(a.assets,a.mode,a.budget)
    else:p.error('mode and assets or four combine files required')
    a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
