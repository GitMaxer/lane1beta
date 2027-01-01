"""Interleaved same-request timings, frozen model, no order/CPU drift bias."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import json
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_compact_walsh_jan01.benchmark import build_gates,ops,mutate
from .benchmark import create_arms,bind,read_check,schedule,timed,MODE_PATH
from .decoder import CostModel

def run(seed,n,regime,model,h):
    g,flat,states,places,receipts,fr,build=build_gates(seed,n,regime);ids=[w for w in states if w!='duplicate']
    allarms=create_arms(model);modes=('adaptive_2m','adaptive_static_2m','adaptive_256k','dense_2m','dense_256k','walsh_2m','walsh_256k','packed_flat')
    arms={k:allarms[k]for k in modes};keys=tuple(key(w,places[w])for w in states)+(key('spare',('lab','missing',7)),)
    phases=[]
    for phase,workload in (('initial','uniform'),('hot_shift','hot'),('mask_growth','alternating'),('revoke','scan'),('single_witness','opposite')):
        if phase not in ('initial','hot_shift'):
            mutate(g,ops(phase,states,places,receipts,ids));mutate(flat,ops(phase,states,places,fr,ids))
        truth={};baseline={}
        for start in range(0,len(keys),16):
            batch=keys[start:start+16]
            for k,(status,f)in zip(batch,g.issued.read_batch(batch),strict=True):
                actual=factual(g.owner,_probe(k)).paired
                if actual.rows:truth[k]=actual;baseline[k]=f
        readers={};initial={}
        for mode,c in arms.items():
            (read,propose),bind_ms=timed(lambda:bind(mode,c,g,flat));readers[mode]=read
            initial[mode]=dict(bind_ms=bind_ms,cache=c.accounting()if c else {})
        batches=schedule(keys,g.issued.memory,seed+len(phases)*101,workload,24);rng=np.random.default_rng(seed+len(phases)*1009)
        rows=[];counts={mode:[0,0]for mode in modes};worst={mode:0. for mode in modes}
        for batch in batches:
            row={}
            for mode in rng.permutation(modes):
                out,ms=timed(lambda:readers[mode](batch));p,q,e=read_check(batch,out,truth,baseline,mode)
                counts[mode][0]+=p;counts[mode][1]+=q;worst[mode]=max(worst[mode],e);row[str(mode)]=ms
            rows.append(dict(size=len(batch),timing=row))
        summary={}
        for mode,c in arms.items():
            summary[mode]=dict(positive=counts[mode][0],negative=counts[mode][1],max_error=worst[mode],bind_ms=initial[mode]['bind_ms'],total_ms=sum(r['timing'][mode]for r in rows)+initial[mode]['bind_ms'],
                               median16=median(r['timing'][mode]for r in rows if r['size']==16),cache_before=initial[mode]['cache'],cache_after=c.accounting()if c else {})
        ratios={ref:median(r['timing']['adaptive_2m']/r['timing'][ref]for r in rows)for ref in ('dense_2m','walsh_2m','packed_flat')}
        ratios['tiny_vs_walsh']=median(r['timing']['adaptive_256k']/r['timing']['walsh_256k']for r in rows)
        phases.append(dict(phase=phase,workload=workload,summary=summary,paired_ratios=ratios,rows=rows))
        print(seed,n,phase,ratios,flush=True)
    return dict(seed=seed,n=n,regime=regime,model_sha256=h,build=build,phases=phases)
if __name__=='__main__':
    raw=MODE_PATH.read_bytes();model=CostModel.parse(json.loads(raw));h=sha256(raw).hexdigest();out=[]
    for seed,n,regime in ((22053,48,'mixed'),(22057,72,'skew'),(22059,24,'dense')):
        out.append(run(seed,n,regime,model,h))
    Path(__file__).with_name('paired_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
