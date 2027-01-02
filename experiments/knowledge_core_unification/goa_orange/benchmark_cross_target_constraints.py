"""Fresh actual time-window chart source cells, conjunction decisions."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from . import benchmark_triangle_transport as prep
from .triangle_transport import AffineImage,triangle_cell,box_cell,simplex_box,triangular_envelope,encode_source
from .cross_target_constraints import decide_images
from .prepare_chain_shards import file_hash

SEEDS={'MHEALTH':(17011,17021,17027,17029,17033,17041),'PAMAP2':(17107,17117,17123,17137,17159,17167)}
DEPTHS=(2,4,6)

def constraints(F):
    # All thresholds computed from fitted FIT map outputs; no labels or CAL
    # tuning. Opposing chart-axis constraints intentionally stress conflicting
    # conditions; mixed comparison/sum constraints stress joint geometry.
    d=F.shape[1]//2;tasks=[]
    for k in range(4):
        C=np.zeros((2,2*d));C[0,k]=-1;C[1,k+d]=1
        # Simultaneous high first chart and low second chart relative to own FIT median.
        t=np.quantile(F@C.T,.50,axis=0)-.10
        tasks.append((f'opposed_axis{k}',C,t))
    for k in range(2):
        C=np.zeros((2,2*d));C[0,k]=1;C[0,k+d]=-1;C[1,k]=1;C[1,k+d]=1
        t=np.quantile(F@C.T,.40,axis=0)
        tasks.append((f'difference_sum{k}',C,t))
    return tasks

def full_truth(y,C,t):
    return bool(np.all(y@C.T<=t))

def case(root,meta):
    path=root/meta['source_path'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    def target(name):
        p=root/meta[name+'_path'];assert file_hash(p)==meta[name+'_sha']
        with np.load(p,allow_pickle=False)as z:assert np.array_equal(z['ids'],s[name+'_id']);return z['y']
    Y=target('fit');g=s['fit_g'];parts=tuple(map(set,(g,s['cal_g'],s['held_g'])));assert all(not a&b for i,a in enumerate(parts)for b in parts[i+1:])
    mu,scale,_,fitx,maps,fitms=prep.fit_maps(s['fit_x'],Y,g);p,x=encode_source(s['held_x'],mu,scale);_,cx=encode_source(s['cal_x'],mu,scale);d=x.shape[1];F=d//2
    fp=np.column_stack(tuple(fitx@m[0]+m[1]for m in maps));pred=np.column_stack(tuple(x@m[0]+m[1]for m in maps));cp=np.column_stack(tuple(cx@m[0]+m[1]for m in maps));tasks=constraints(fp[:]);digest=sha256(pred.tobytes()+cp.tobytes());lo,hi=simplex_box(F)
    known=np.isin(s['held_act'],meta['known']);results=[]
    for depth in DEPTHS:
      for method in ('triangle','box'):
        start=perf_counter();decisions=[]
        for i,point in enumerate(x):
            cell=triangle_cell(triangular_envelope(p[i],(depth,)*F),str(s['held_id'][i]))if method=='triangle'else box_cell(point.reshape(F,2),(depth,)*F,lo,hi,str(s['held_id'][i]));assert cell is not None
            ims=tuple(AffineImage(cell,m[0],m[1])for m in maps);one=[]
            for j,(name,C,t) in enumerate(tasks):
                ds=decide_images(ims,C,t,rational_audit=(i==0));truth=full_truth(pred[i],C,t)
                for k,v in ds.items():
                    if v.status=='all_satisfy' and not truth or v.status=='none_satisfy' and truth:raise ArithmeticError('false decision against full mapped coordinate')
                digest.update(repr((name,tuple((k,v.status,v.certificate)for k,v in ds.items()))).encode());one.append(ds)
            decisions.append(one)
        results.append((depth,method,decisions,1000*(perf_counter()-start)))
    commit=digest.hexdigest();CY=target('cal');HY=target('held');cal=np.column_stack(tuple((CY[:,j]-m[2])/m[3]for j,m in enumerate(maps)));actual=np.column_stack(tuple((HY[:,j]-m[2])/m[3]for j,m in enumerate(maps)));cal_error=float(np.sqrt(np.mean((cp-cal)**2)));actual_error=np.mean((pred-actual)**2,axis=1);rows=[]
    for depth,method,decisions,ms in results:
      for scope,mask in [('known',known),('held_activity',~known)]:
       for j,(name,C,t) in enumerate(tasks):
        full=np.asarray([full_truth(v,C,t)for v in pred]);truth=np.asarray([full_truth(v,C,t)for v in actual])
        for a in ('joint','independent_chart','independent_interval'):
            ds=[v[j][a]for v in decisions];status=np.asarray([v.status for v in ds]);allp=status=='all_satisfy';none=status=='none_satisfy';known_dec=allp|none;multi=np.asarray([len([x for x in v.certificate if x])>1 for v in ds]);false_full=(allp&~full)|(none&full);false_truth=(allp&~truth)|(none&truth)
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],source=meta['source'],scope=scope,method=method,depth=depth,bits=2*depth*F,task=name,arm=a,rows=int(mask.sum()),full_true=int((mask&full).sum()),actual_true=int((mask&truth).sum()),full_vs_actual_disagree=int((mask&(full!=truth)).sum()),all_satisfy=int((mask&allp).sum()),none_satisfy=int((mask&none).sum()),unresolved=int((mask&~known_dec).sum()),multi_constraint_none=int((mask&none&multi).sum()),false_full=int((mask&false_full).sum()),false_actual=int((mask&false_truth).sum()),cal_target_rms=cal_error,held_target_rms=float(np.sqrt(np.mean(actual_error[mask]))),model_bytes=sum(m[0].nbytes+m[1].nbytes+m[2].nbytes+m[3].nbytes for m in maps)+mu.nbytes+scale.nbytes,source_fit_bytes=s['fit_x'].nbytes,source_query_bytes=s['held_x'].nbytes,fit_target_bytes=Y.nbytes,cal_target_bytes=CY.nbytes,held_audit_bytes=HY.nbytes,fit_ms=fitms,decision_all_tasks_ms=ms,execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],source=meta['source'],prediction_commitment=commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prep.SEEDS=SEEDS;prep.prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for c in m['cases']:
        cases.append(case(a.shards,c));print(c['dataset'],c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.cross-target-constraints.v1',manifest=m,cases=cases),sort_keys=True,allow_nan=False))
