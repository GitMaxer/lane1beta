"""Offline localization/readout audit of actual native Stage7 receipts.

No core construction or physiology simulation; recomputes the mathematical
stock transfer from actual recorded branch activity and alpha and compares
the result to what the native step returned. No claim that this alone
establishes biological causation or learned semantics.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from ..vsa2_stage6.physical import learn,score
ARMS=('native_bound','contrast_bound','postgain_bound','contrast_sham','centered_bound')
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,float)**2)))
def panel(rows,key):return np.stack([np.asarray(x['raw'][key],float) for x in rows])
def residual(x):
    y=x.reshape(4,3,*x.shape[1:]);return y-y.mean(1,keepdims=True)
def audit(rows):
    out=[]
    for seed in sorted({r['seed'] for r in rows}):
        rr=[r for r in rows if r['seed']==seed and r['track']=='physical'];gg=[r for r in rows if r['seed']==seed and r['track']=='generation']
        y=np.tile(np.arange(3),4);arms={}
        for arm in ARMS:
            xs=sorted((r for r in rr if r['arm']==arm),key=lambda q:(q['cue'],q['sense']))
            if len(xs)!=12:raise ValueError('incomplete physical panel')
            b=panel(xs,'branch');a=panel(xs,'alpha');stock=panel(xs,'stock');g=panel(xs,'sent')
            linear=(b*a).sum(-1)
            exact=8*np.tanh(.18*linear+.025*linear**2)
            derivative=8*(1-np.tanh(.18*linear+.025*linear**2)**2)*(.18+.05*linear)
            assert np.max(abs(exact-stock))<3e-5
            m={}
            for key in ('branch','stock','sent','mesh','spikes','l5'):
                v=panel(xs,key).reshape(12,-1);q=score(learn(v[:6],y[:6]),v[6:],y[6:]);m[key]=(q['correct'],q['wrong'],q['refused'])
            # Phase vs state: removing across-state mean at identical cue and
            # tick isolates state contrast; overall variance includes time.
            st=rms(residual(stock));lin=rms(residual(linear));post=rms(residual(g))
            arms[arm]=dict(stock_formula_max_error=float(np.max(abs(exact-stock))),
                native_derivative_quantile=np.quantile(derivative,[.05,.5,.95]).tolist(),
                linear_state_contrast_rms=lin,stock_state_contrast_rms=st,delivered_state_contrast_rms=post,
                delivered_to_stock_ratio=post/max(st,1e-12),stock_to_linear_ratio=st/max(lin,1e-12),
                sent_mean=float(g.mean()),sent_rms=rms(g),stock_mean=float(stock.mean()),
                event_readout=m)
        base=next(r for r in rr if r['arm']=='contrast_bound' and r['cue']==2 and r['sense']==0)
        ab=[]
        for r in sorted((q for q in rr if q['arm']=='contrast_ablation'),key=lambda q:q['ablate']):
            ab.append(dict(channel=r['ablate']+1,delta_sent_rms=rms(np.asarray(r['raw']['sent'])-base['raw']['sent']),
                delta_mean=float(np.asarray(r['raw']['sent']).mean()-np.asarray(base['raw']['sent']).mean()),
                mesh_l2=float(np.linalg.norm(np.asarray(r['raw']['mesh'])-base['raw']['mesh'])),
                spike_l2=float(np.linalg.norm(np.asarray(r['raw']['spikes'])-base['raw']['spikes']))))
        if len(ab)!=7:raise ValueError('incomplete D1..D7 ablations')
        out.append(dict(seed=seed,physical_rows=len(rr),arms=arms,ablation_energy=ab,
                    free_generation=dict(n=len(gg),finish=dict(Counter(r['finish'] for r in gg)),nonempty=sum(bool(r['ids']) for r in gg),
                    actual_ticks=sum(r['physical_ticks'] for r in gg),full_vocab=all(r['registered_vocab']==50257 for r in gg))))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with a.raw.open() as f:r=audit([json.loads(l) for l in f])
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
