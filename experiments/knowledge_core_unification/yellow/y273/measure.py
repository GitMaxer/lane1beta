"""Audit intrinsic geometry using real Y268 captures, independent of FP32 receipt."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .compact import MeshFactor,frames,windows
from ..y268.audit import verify,decode
from ..y270.identify import Response,MODES,LAMBDAS,ANCHORS

def run(d):
    checked=verify(d);c=d['capture'];W=decode(c['encoder']).astype(float);f=MeshFactor(W)
    assert f.verify(W)
    factor_times=[]
    for _ in range(5):
        st=time.perf_counter();MeshFactor(W);factor_times.append(time.perf_counter()-st)
    summary=[];max_native=0.;max_proj=0.;max_gram=0.;nframe=0;direct_payload=compact_payload=0
    data=[]
    for r in c['rows']:
        a=frames(decode(r['raw']),r['winners']);v=a@W;z=f.encode(a)
        orig=decode(r['vectors'])
        max_native=max(max_native,float(np.max(abs(v-orig))));max_proj=max(max_proj,float(np.max(abs(v-f.decode(z)))))
        max_gram=max(max_gram,float(np.max(abs(v@v.T-z@z.T))))
        nframe+=len(a);direct_payload+=v.nbytes;compact_payload+=z.nbytes
        data.append((r,v,z))
    for width in (256,512):
        groups={};rows={k:[] for k in ('fit','val','gaincal','held')}
        for r,v,z in data:
            if r['split']=='basis':continue
            # Reuse the exact fixed final / tick2+tick4 window definitions.
            v=windows(v,128 if width==256 else 256);z=windows(z,128 if width==256 else 256)
            source=r['source'];g=r['gains'][1]
            rows[r['split']].append((source,g,v[0],v[1],z[0],z[1]))
            if r['split']=='fit':groups.setdefault(source,{})[g]=(v[0],v[1],z[0],z[1])
        X=np.stack([next(iter(v.values()))[0] for v in groups.values()]);C=np.stack([next(iter(v.values()))[2] for v in groups.values()])
        Y=np.stack([np.stack([v[g][1] for v in groups.values()]) for g in ANCHORS]);D=np.stack([np.stack([v[g][3] for v in groups.values()]) for g in ANCHORS])
        models={};results={};comparisons=0;max_error=0.;max_mse=0.
        def mse(m,rr,compressed=False):
            return float(np.mean([np.mean((m.read(t[4 if compressed else 2],t[1])-t[5 if compressed else 3])**2)/(2 if compressed else 1) for t in rr]))
        for mode in MODES:
            if mode=='nearest':continue
            opts=[(Response(X,Y,mode,l),Response(C,D,mode,l)) for l in LAMBDAS]
            a=[mse(o[0],rows['val']) for o in opts];b=[mse(o[1],rows['val'],True) for o in opts]
            np.testing.assert_allclose(a,b,rtol=1e-9,atol=2e-13)
            i=int(np.argmin(a));j=int(np.argmin(b));assert abs(b[i]-b[j])<2e-13
            models[mode]=opts[i];results[mode]=dict(ridge=LAMBDAS[i],compressed_best=LAMBDAS[j])
        l=results['candidate']['ridge'];models['nearest']=(Response(X,Y,'nearest',l),Response(C,D,'nearest',l));results['nearest']=dict(ridge=l)
        for mode,(a,b) in models.items():
            for split,rr in rows.items():
                for _,g,x,y,z,t in rr:
                    u=a.read(x,g);v=f.decode(b.read(z,g));err=float(np.max(abs(u-v)));max_error=max(max_error,err)
                    np.testing.assert_allclose(u,v,atol=2e-12,rtol=1e-9);comparisons+=1
                aa=mse(a,rr);bb=mse(b,rr,True);max_mse=max(max_mse,abs(aa-bb));np.testing.assert_allclose(aa,bb,atol=2e-13,rtol=1e-9)
                results[mode][split]=dict(direct_mse=aa,intrinsic_mse=bb)
        a,b=models['candidate'];cases=rows['held'];times={}
        cold={}
        for key,x0,y0 in (('direct',X,Y),('intrinsic',C,D)):
            samples=[]
            for _ in range(5):
                start=time.perf_counter()
                for _ in range(30):Response(x0,y0,'candidate',l)
                samples.append((time.perf_counter()-start)/30)
            cold[key]=float(np.median(samples))
        for mode in ('direct','intrinsic','decoded'):
            def call():
                if mode=='direct':return [a.read(t[2],t[1]) for t in cases]
                if mode=='intrinsic':return [b.read(t[4],t[1]) for t in cases]
                return [f.decode(b.read(t[4],t[1])) for t in cases]
            call();samples=[]
            for _ in range(5):
                start=time.perf_counter()
                for _ in range(50):call()
                samples.append(time.perf_counter()-start)
            times[mode]=float(np.median(samples))
        summary.append(dict(width=width,comparisons=comparisons,max_prediction_delta=max_error,max_mse_delta=max_mse,
                            fit_direct_bytes=X.nbytes+Y.nbytes,fit_intrinsic_bytes=C.nbytes+D.nbytes,timings=times,cold_fit_seconds=cold,models=results))
    return dict(seed=checked['seed'],frames=nframe,raw_projected_fp32_max_delta=max_native,decode_fp64_max_delta=max_proj,gram_max_delta=max_gram,
                numerical_rank=int(np.linalg.matrix_rank(W)),singular_min=float(f.singular[-1]),singular_max=float(f.singular[0]),
                factor_compile_seconds=float(np.median(factor_times)),direct_payload=direct_payload,intrinsic_payload=compact_payload,original_encoder_bytes=W.nbytes,factor_bytes=f.left.nbytes+f.right.nbytes,
                widths=summary)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=[run(json.loads(v.read_text())) for v in a.paths]
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in out:print(r['seed'],r['numerical_rank'],r['decode_fp64_max_delta'],[(q['width'],q['comparisons'],q['max_prediction_delta'],q['timings']) for q in r['widths']],flush=True)
if __name__=='__main__':main()
