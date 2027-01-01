"""Offline localization of real native response rank and recoverable input.
Consumes actual chart receipts. No new ticks, no lexical target, no intervention.
FIT/CAL/HELD source pools inherited unchanged.
"""
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
import numpy as np
from .native_chart_probe import unpack_receipt

def load(p):
    p=Path(p);b=p.read_bytes()
    d=json.loads(lzma.decompress(b)if p.suffix=='.xz'else b)
    return unpack_receipt(d),sha256(b).hexdigest()

def features(rec):
    frames=rec['frames']
    return {'sent':np.asarray(rec['sent_input'],float),
            **{f'router_t{i+1}':np.asarray(f['router_input'],float)for i,f in enumerate(frames)},
            **{f'mesh_t{i+1}':np.asarray(f['mesh'],float)for i,f in enumerate(frames)},
            'router_trace':np.concatenate([f['router_input']for f in frames]),
            'mesh_trace':np.asarray(rec['mesh_trace_full'],float),
            'l5_raw':np.asarray(rec['l5_raw'],float),'l5_pooled':np.asarray(rec['l5_pooled64'],float),
            'l5_native':np.asarray(rec['l5_native64'],float)}
def metrics(x,fit,held):
    mu=x[fit].mean(axis=0);z=x[held]-mu
    s=np.linalg.svd(z,compute_uv=False);top=s[0] if len(s) else 0
    e=s*s;total=e.sum()
    return {'dims':int(x.shape[1]),'raw_norm':float(np.linalg.norm(x[held])),
            'centered_norm':float(np.linalg.norm(z)),'variation_fraction':float(np.linalg.norm(z)/max(np.linalg.norm(x[held]),1e-12)),
            'rank_rel1e-6':int(np.sum(s>top*1e-6))if top>0 else 0,
            'effective_rank':float(total**2/(e@e))if total>0 else 0.,
            'top5_energy_fraction':float(e[:5].sum()/total)if total>0 else 0.,
            'unique_rows_binary_fp64':len({v.tobytes()for v in x[held]})}
def correlation(a,b,fit,held):
    def gram(x):
        z=x[held]-x[fit].mean(axis=0);norm=np.linalg.norm(z,axis=1,keepdims=True)
        z=z/np.maximum(norm,1e-12)
        return (z@z.T)[np.triu_indices(len(z),1)]
    x,y=gram(a),gram(b)
    if np.std(x)<=1e-15 or np.std(y)<=1e-15:return None
    return float(np.corrcoef(x,y)[0,1])
def recover(x,y,fit,cal,held):
    mu=x[fit].mean(0);ym=y[fit].mean(0)
    z=x-mu;s=max(float(np.linalg.norm(z[fit])/np.sqrt(len(fit))),1e-12);z=z/s
    Y=y-ym;X=z[fit];K=X@X.T
    best=None
    for a in (1e-6,1e-4,.001,.01,.1,1.,10.):
        w=X.T@np.linalg.solve(K+a*np.eye(len(fit)),Y[fit])
        err=float(np.linalg.norm(z[cal]@w-Y[cal]))
        if best is None or err<best[0]:best=(err,a,w)
    _,a,w=best
    base=float(np.linalg.norm(Y[held]));err=float(np.linalg.norm(z[held]@w-Y[held]))
    return {'alpha_from_cal':a,'held_error_over_mean_baseline':err/max(base,1e-12),
            'held_mean_baseline_norm':base,'held_error_norm':err}
def run(data,sha):
    rows=data['rows'];ids=[r['id']for r in rows];fit=np.array([i for i,r in enumerate(rows)if r['split']=='fit'])
    cal=np.array([i for i,r in enumerate(rows)if r['split']=='cal']);held=np.array([i for i,r in enumerate(rows)if r['split']=='held'])
    assert len(fit)==48 and len(cal)==32 and len(held)==32, (len(fit),len(cal),len(held))
    mats={arm:{k:np.stack([features(data['records'][key][arm])[k]for key in ids])for k in features(data['records'][ids[0]][arm])}for arm in ('base','A','B','C','AB','BA')}
    out={}
    for k,x in mats['base'].items():
        z=metrics(x,fit,held);z['source_cosine_gram_corr']=correlation(mats['base']['sent'],x,fit,held)
        z['source_recovery']=recover(x,mats['base']['sent'],fit,cal,held)
        ab,ba=mats['AB'][k][held],mats['BA'][k][held]
        z['ab_ba_norm_contrast']=float(np.linalg.norm(ab-ba))
        z['ab_ba_over_base_variation']=float(np.linalg.norm(ab-ba)/max(z['centered_norm'],1e-12))
        z['ab_ba_exact_distinct']=sum(a.tobytes()!=b.tobytes()for a,b in zip(ab,ba))
        out[k]=z
    # Actual source and router pulse attenuation relative to source contrast.
    return {'seed':data['seed'],'source_receipt_sha256':sha,'source_receipt_physical_ticks':data['physical_ticks'],'added_ticks':0,
            'fit':len(fit),'cal':len(cal),'held':len(held),'metrics':out}
def main():
    p=argparse.ArgumentParser();p.add_argument('receipts',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    rows=[run(*load(r))for r in a.receipts];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        print('seed',r['seed'])
        for k,m in r['metrics'].items():
            print(k,'rank',m['rank_rel1e-6'],'eff',round(m['effective_rank'],2),'var',round(m['variation_fraction'],4),
                  'gram',round(m['source_cosine_gram_corr'],3)if m['source_cosine_gram_corr']is not None else None,
                  'input recover',round(m['source_recovery']['held_error_over_mean_baseline'],3),'ABBA',m['ab_ba_exact_distinct'])
if __name__=='__main__':main()
