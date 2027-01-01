"""Empirical CPU cost calibration from separate native tick receipts.

Plan median/p90 from FIT owner only; never treats timing as hard resource cap.
Post-choice work proxy regression is diagnostic, not used before action.
"""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
PLANS=('original','tensor','phasor','hybrid')
COUNTS=('phase_channels','hash_terms','products','fft_bins','fold_additions',
        'memory_macs','weight_muls','normalization_terms','reindex_terms',
        'source_sign_terms','pair_address_terms','diagnostic_count_terms',
        'support_scan_terms','complex_products','complex_additions')
def rows(owner):
    r=[]
    for plan in PLANS:
        for x in owner['arms'][plan]['records']:
            if x['warmup']:continue
            r.append((plan,float(x['reader_ns']/1000),[x['cost'].get(k,0)for k in COUNTS],x['atp'],x['ado']))
    return r
def summarize(fit,held):
    a=rows(fit);b=rows(held)
    Y=np.array([r[1] for r in a]);X=np.array([r[2] for r in a]);yb=np.array([r[1]for r in b]);xb=np.array([r[2]for r in b])
    totals=X.sum(axis=1);tb=xb.sum(axis=1)
    scale=max(np.linalg.norm(totals),1e-12);fit_linear=float(totals@Y/(totals@totals))
    # Nonnegative fit for decomposed work + intercept. Characteristic scales
    # only fit data; no artificial units or claim hardware operation timing.
    norms=np.maximum(np.max(X,axis=0),1.)
    z=np.c_[np.ones(len(X)),X/norms];zz=np.c_[np.ones(len(xb)),xb/norms]
    # Fit log? prefer real latency robust against concurrency tails via
    # median clipping declared p95 of fit only.
    coef,_=nnls(z,np.minimum(Y,np.quantile(Y,.95)))
    plans={p:dict(median=float(np.median([r[1]for r in a if r[0]==p])),
                  p90=float(np.quantile([r[1]for r in a if r[0]==p],.90))) for p in PLANS}
    h={p:dict(median=float(np.median([r[1]for r in b if r[0]==p])),
              p90=float(np.quantile([r[1]for r in b if r[0]==p],.90))) for p in PLANS}
    predictors={'work_scalar':tb*fit_linear,'work_nnls':zz@coef,
                'plan_median':np.array([plans[r[0]]['median']for r in b]),
                'plan_p90':np.array([plans[r[0]]['p90']for r in b])}
    stats={}
    for name,p in predictors.items():
        stats[name]={'mae_us':float(np.mean(abs(p-yb))),
                     'median_absolute_error_us':float(np.median(abs(p-yb))),
                     'fraction_under_prediction':float(np.mean(yb>p)),
                     'plan_medians':{plan:float(np.median(p[[r[0]==plan for r in b]])) for plan in PLANS}}
    return {'fit_seed':fit['seed'],'held_seed':held['seed'],'fit_n':len(a),'held_n':len(b),
            'fit_plan_latency_us':plans,'held_observed_us':h,'work_scalar_us_per_term':fit_linear,
            'work_nnls_intercept_us':float(coef[0]),
            'work_nnls_weights_us_per_term':dict(zip(COUNTS,map(float,coef[1:]/norms))),
            'held_predictors':stats,'warning':'same source token-ID panel, different physical seeds; contention; latency not hard upper bound or energy; work model evaluated post-choice only'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    x=json.loads(lzma.decompress(a.receipt.read_bytes()) if a.receipt.suffix=='.xz' else a.receipt.read_bytes())
    if [v['seed']for v in x]!=[12161,12163]:raise ValueError('predeclared FIT 12161 and held 12163 required')
    d=summarize(*x);a.out.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d,indent=2))
if __name__=='__main__':main()
