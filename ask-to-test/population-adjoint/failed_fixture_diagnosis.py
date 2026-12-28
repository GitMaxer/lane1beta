"""Reproduce two candidate finite-difference residuals, unchanged fixture and directions.
Source native FP32 objective vs independent full-FP64 autograd and finite differences.
"""
import json,torch
import torch.nn.functional as F
from types import SimpleNamespace
from test_scalable_credit import _loop,_frames
from ziwago.cognition.language import scalable_events as se
from ziwago.cognition.language.role_product import fit_product
from population_adjoint import adjusted_credit,assembled,oracle,oracle_forward

torch.set_num_threads(1)
for code in (None,'role-product'):
    loop=_loop(4);ticks=7;onset=False
    if code:
        loop.select_onset_code(code);loop.role_basis=fit_product(torch.randn(8,2,64,generator=torch.Generator().manual_seed(606)))
    g=torch.Generator().manual_seed(91);frames=_frames(ticks);prior=torch.linspace(-.8,1.1,64);out=SimpleNamespace(zone_event_frames=frames,language_onset=False);credit=torch.randn(loop.d_features,generator=g)*.03
    loop.last_features[64:128].copy_(prior);loop.predict(out,[])
    stock=assembled(loop,frames,se.local_credit(loop,frames,prior,onset,credit));fix=assembled(loop,frames,se.local_credit(loop,frames,prior,onset,adjusted_credit(loop,onset,credit)));_,grad64,meta=oracle(loop,frames,prior,onset,credit)
    src=torch.cat([f.mesh_final_source for f in frames]).long();ff=torch.stack([f.zone_afferents[:,0,:] for f in frames]).double();base64=[torch.cat([f.mesh_activity for f in frames]).double(),loop.mesh_vector_encoder.double(),loop.temporal_encoder.double()]
    for key,index,params in [('encoder',1,[loop.mesh_vector_encoder]),('temporal',2,[loop.temporal_encoder]),('activity',0,[f.mesh_activity for f in frames])]:
        d=F.normalize(torch.randn(fix[index].shape,generator=g).flatten(),dim=0).view_as(fix[index]);orig=[p.clone() for p in params]
        native=[];wide=[]
        for eps in (.1,.02,.004,.001,.0002):
            def at(scale):
                for p,old,part in zip(params,orig,d.chunk(len(params)),strict=True):p.copy_(old+scale*part)
                loop.last_features[64:128].copy_(prior);return float(loop.cortical_features(out).dot(credit))
            native.append((eps,(at(eps)-at(-eps))/(2*eps)));at(0.)
            def wide_at(scale):
                arr=[x.clone() for x in base64];arr[index]+=scale*d.double()
                f,_=oracle_forward(*arr,src,ff,prior.double(),False,loop.temporal_bins,loop.rate_feature_scale,None)
                return float(f.dot(credit.double()))
            wide.append((eps,(wide_at(eps)-wide_at(-eps))/(2*eps)))
        print(json.dumps({'stage':'fixture_direction','code':code or 'ordinary','component':key,'stock_FP32':float((stock[index]*d).sum()),'corrected_FP32':float((fix[index]*d).sum()),'oracle_FP64':float((grad64[index]*d.double()).sum()),'native_FP32_finite_diff':native,'independent_FP64_finite_diff':wide,'population_norm':meta['population_norm'],'source_restored':all(torch.equal(p,old) for p,old in zip(params,orig))},allow_nan=False),flush=True)
