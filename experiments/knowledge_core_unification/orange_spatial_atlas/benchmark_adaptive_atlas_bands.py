"""A58 equal persistent 256/512D global/local geometry, true observed keys.
Learn geometric partition solely from FIT S/V, allocate bands by counts,
select load weighting on CAL. Actual bank FP32 roundtrip and full vocab.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .benchmark_matrix_geometry import Phase
from .adaptive_atlas_bands import MedianTree,LocalBands
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .benchmark_crossed_readers import TRAIN,DEV,top
from .benchmark_factored_binding import banks
from .benchmark_blocked_relation_atlas import pin
from .lazy_phase_source import CanonicalPhaseSource
from .role_binding import RoleBinding
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ziwago.core.sdr import CompositionalVSABPEEncoder

def read(g,b,weight,noise,seed):
    rng=np.random.default_rng(seed);queries=defaultdict(list);p=np.full(len(b),-1,int);l=0;dims=[]
    for i,bank in enumerate(b):
        if isinstance(g,Phase):
            C=g.encode(bank[None])[0].astype(np.float32)
            if noise:C=(C+noise*unit(rng.normal(size=C.shape))*np.linalg.norm(C)).astype(np.float32)
            q=g.query(C[None],bank[None,0,:2])[0];V=g.V
            l+=len(bank)
        else:
            C,alloc,counts=g.encode(bank)
            if noise:
                d=rng.normal(size=(len(C),2));d=unit(d.ravel()).reshape(d.shape)
                C=(C+noise*(d[:,0]+1j*d[:,1])*np.linalg.norm(C)).astype(np.complex64)
            q=g.query(C,alloc,counts,bank[0,:2],weight=weight);V=g.phase.V
            l+=int(counts[g.route(bank[0,:2])])
        if q is None:continue
        queries[len(q)].append((i,q));dims.append(len(q))
    for k,data in queries.items():
        ii=[v[0]for v in data];x=unit(np.stack([v[1]for v in data])).astype(np.float32)
        table=unit(V[:,:k]).astype(np.float32);p[ii]=top(x@table.T)
    return dict(correct=int((p==b[:,0,2]).sum()),n=len(b),refused=int((p<0).sum()),mean_local_load=l/len(b),mean_read_dims=float(np.mean(dims))if dims else 0.)
def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt';verify(vp,ASSETS['vocab.json']);verify(mp,ASSETS['merges.txt'])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    f=set(triples(assets/'ud-ewt/en_ewt-ud-train.conllu',TRAIN,enc));cal=set(triples(assets/'ud-ewt/en_ewt-ud-dev.conllu',DEV,enc))-f
    held=set(triples(assets/'ud-gum/en_gum-ud-test.conllu',UD['gum'],enc)+triples(assets/'ud-pud/en_pud-ud-test.conllu',UD['pud'],enc))-f-cal
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));src=CanonicalPhaseSource(tab.bins,pin(g0),512)
    z=np.concatenate([src.rows(np.arange(i,min(i+512,src.vocab_size)))for i in range(0,src.vocab_size,512)])
    keys=np.asarray(sorted({x[:2]for x in f}),int)
    loads=(4,8,16,32);C={n:np.asarray(banks(np.array(sorted(cal),int),[n],48,rng))for n in loads};T={n:np.asarray(banks(np.array(sorted(held),int),[n],96,rng))for n in loads}
    out=[]
    for width in (256,512):
        phase=Phase(z,width,seed+23000);k=phase.z[keys]
        x=RoleBinding.real((k[:,0,phase.perm[0]]*k[:,1,phase.perm[1]])[:,:32])
        tree4=MedianTree.fit(x,4);tree2=MedianTree.fit(x,2)
        specs={'global':phase,'local4-fixed':LocalBands(phase,tree4,global_bands=0,adaptive=False),
               'local4-adaptive':LocalBands(phase,tree4,global_bands=0,adaptive=True),
               'hybrid2-adaptive':LocalBands(phase,tree2,global_bands=1,adaptive=True)}
        if width==512:specs['hybrid4-adaptive']=LocalBands(phase,tree4,global_bands=1,adaptive=True)
        stats=[]
        for n in loads:
            for name,g in specs.items():
                options=[]
                for w in ([0.]if name=='global'or name.startswith('local')else [0.,.5,1.]):
                    a=read(g,C[n],w,0.,seed+n);b=read(g,C[n],w,.3,seed+n);options.append((a['correct']+b['correct'],-w,w,a,b))
                _,_,w,a,b=max(options,key=lambda k:(k[0],k[1]))
                h={str(q):read(g,T[n],w,q,seed+n)for q in (0.,.3,.6)}
                stats.append(dict(load=n,arm=name,cal_weight=w,cal_clean=a,cal_noise=b,held=h,point_bytes=width*4,chart_bytes=phase.chart_bytes+(0 if name=='global'else g.tree.bytes),
                                  candidate_full_bytes=phase.V.nbytes,route_fit_keys=len(keys)))
                print(seed,width,n,name,h['0.0']['correct'],round(h['0.0']['mean_read_dims'],1),flush=True)
        out.append(dict(width=width,stats=stats))
    assert generation(enc)==g0;return dict(seed=seed,source_bytes=src.memory_bytes,vocab=len(z),fit=len(f),cal=len(cal),held=len(held),results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (11701,11702,11703):
        r=run(seed,a.assets);out.append(r);Path(__file__).with_name('A58_RESULTS.json').write_text(json.dumps(dict(scope='fitted key-only median partitions, adaptive integer band budgets from observed key loads, exact FP32 storage and complete BPE retrieval; no native',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
