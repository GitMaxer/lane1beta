"""Actual C source geometry with hidden synthetic common operator chart.
No native physical ticks or semantic claims; test representation rank/conditioning.
"""
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
import numpy as np
from ziwago.core.harmonic_microzones import compile_native_tokens
from ..blue_zone_activation.benchmark import make_core
from ..blue_zone_activation.geometry import Geometry,unit
from ..blue_zone_activation.fast import WalshGeometry
from .phasors import unpack_real
from .latent_chart import acquire_latent_chart
from .local_unitary import _procrustes
from .benchmark_latent_chart import world,rows_for,sequential,test_paths,projector_overlap
from .learn_phase import relative_error

def run(seed,ids,assets):
    r=np.random.default_rng(seed+31)
    core=make_core(seed,assets);clock=int(core.chemistry.tick)
    try:table=compile_native_tokens(core.vsa_encoder,tuple(map(int,ids)),dtype=np.float64)
    finally:
        end=int(core.chemistry.tick);core.close()
    if clock!=end:raise AssertionError('no physical ticks expected')
    data=unit(table.flat).reshape(3,192,64);rows=[]
    for mode,G in [('qr',Geometry),('walsh',WalshGeometry)]:
        geo=G(seed+929);x=unpack_real(np.stack([geo.frame(data[:,i],'factorized').h for i in range(192)]))
        fit,cal,held=x[:96],x[96:144],x[144:]
        for law in ('shared_pair','dense_global','shared_commuting'):
          bank,q,groups=world(r,law,opcount=8)
          for noise in (0.,.05,.15):
            f,c=rows_for(r,bank,fit,cal,noise)
            a=acquire_latent_chart(f,c,seed=seed,attempts=8)
            dense={name:_procrustes(*f[name],1e-8)[0]for name in f}
            p=('0','1','2','3','4','5','6','7')
            target=sequential(bank,held,p);control=sequential(dense,held,p)
            rec=dict(mode=mode,law=law,noise=noise,status=a.status,
                     fit_sv_ratio=float(np.linalg.svd(fit,compute_uv=False)[-1]/np.linalg.svd(fit,compute_uv=False)[0]),
                     cal_sv_ratio=float(np.linalg.svd(cal,compute_uv=False)[-1]/np.linalg.svd(cal,compute_uv=False)[0]),
                     dense_error=relative_error(target,control),
                     dense_bank_bytes=sum(x.nbytes for x in dense.values()),
                     fit_leak=a.fit_leak,commutator_alignment=a.commutator_alignment)
            if a.model is not None:
                model=a.model;pred=model.apply_path(held,p)
                ab,ba=model.apply_path(held,('0','1')),model.apply_path(held,('1','0'))
                truth_ab,truth_ba=sequential(bank,held,('0','1')),sequential(bank,held,('1','0'))
                rec.update(error=relative_error(target,pred),inverse_error=relative_error(held,model.apply_path(pred,p,inverse=True)),
                           bank_bytes=model.parameter_nbytes,projector_overlap=projector_overlap(model,q,groups)if law=='shared_pair'else None,
                           order_correct=int(np.sum(np.linalg.norm(ab-truth_ab,axis=1)<np.linalg.norm(ab-truth_ba,axis=1))+np.sum(np.linalg.norm(ba-truth_ba,axis=1)<np.linalg.norm(ba-truth_ab,axis=1))))
            rows.append(rec)
        print(seed,mode,flush=True)
    return dict(seed=seed,ids=ids.tolist(),source_sha=sha256(table.bins.tobytes()).hexdigest(),physical_ticks=end-clock,rows=rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args()
    seeds=(13577,13591,13613,13619)
    ids=np.random.default_rng(13571).permutation(np.arange(32,50256))[:len(seeds)*576].reshape(-1,576)
    rows=[run(s,v,a.assets)for s,v in zip(seeds,ids)]
    Path(__file__).with_name('native_latent_chart_evidence.json.xz').write_bytes(lzma.compress(json.dumps(rows,allow_nan=False).encode()))
    flat=[r for g in rows for r in g['rows']]
    for law in ('shared_pair','dense_global','shared_commuting'):
      for noise in (0.,.05,.15):
        g=[r for r in flat if r['law']==law and r['noise']==noise];q=[r for r in g if 'error'in r]
        print(law,noise,len(q),'/',len(g),'chart',float(np.median([r['error']for r in q]))if q else None,'dense',float(np.median([r['dense_error']for r in g])), 'order',sum(r['order_correct']for r in q),len(q)*96)
if __name__=='__main__':main()
