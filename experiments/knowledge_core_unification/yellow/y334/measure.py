"""Archive-only diagnostic of all-seen secant protection on actual event geometry."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y332.measure import measure as baseline_measure
from ..y332.geometry import feature,old_span
from ..y295.native import unpack
from ..y250.readout import metrics
from .secant import step
MODES=('phase1','phase2','all1','all2')
def measure(doc):
    reference=baseline_measure(doc);c=doc['capture'];m=c['manifest'];groups=m['groups'];labels={s:np.asarray(m['truth'][s]['target']) for s in m['subjects']};d=len(next(iter(labels.values())))
    scores={};swap={};drifts={};steps={}
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    def feat(r):
        if r['first'] is None:return None
        z=r['rows'][r['first']];assert z['current_events']>0
        return feature(unpack(z['lanes']['basal']),'centered')
    for arm,ac in c['arms'].items():
        scores[arm]={};drifts[arm]={};steps[arm]={}
        for mode in MODES:
            M=np.zeros((256,d),dtype=np.float64);history=[];old=[];qold=None;scores[arm][mode]={};drifts[arm][mode]=0.;steps[arm][mode]=dict(applied=0,refused=0,ratio_max=0.)
            cap=int(mode[-1])
            def values(rows,swapped=False):
                v={g:[] for g in groups};lex=[]
                for r in rows:
                    x=feat(r)
                    if x is None:continue
                    s=r['address_source'] if swapped else r['source'];g='old' if s in groups['old'] else 'new';pred=x@M
                    v[g].append((labels[s],pred));lex.append((labels[r['source']],pred))
                return ({g:summarise(z) for g,z in v.items()},dict(swapped=summarise(v['old']+v['new']),lexical=summarise(lex)))
            for part in ('old','new'):
                ph=ac['phases'][part]
                for r in ph['training']:
                    x=feat(r)
                    if x is None:continue
                    s=r['source'];protected=history if mode.startswith('all') else (old if part=='new' else [])
                    Q=old_span(protected,256) if mode.startswith('all') else (qold if part=='new' else None)
                    prev=M;M,v=step(M,x,labels[s],Q,cap);stats=steps[arm][mode];stats['applied']+=int(v['applied']);stats['refused']+=int(not v['applied']);stats['ratio_max']=max(stats['ratio_max'],v['ratio'])
                    if protected:
                        drift=float(np.max(abs(np.asarray(protected)@(M-prev))));drifts[arm][mode]=max(drifts[arm][mode],drift);assert drift<=1e-9
                    if part=='old':old.append(x)
                    history.append(x)
                if part=='old':qold=old_span(old,256)
                scores[arm][mode][part]=values(ph['read'])[0]
                if mode=='phase1':
                    for k,v in scores[arm][mode][part].items():
                        ref=reference['scores'][arm]['basal_centered'][part]['protect'][k]
                        assert v['count']==ref['count'] and abs(v['mse']-ref['mse'])<1e-14
            if arm=='address':swap[mode]=values(ac['swap'],True)[1]
    sc=scores['address'];P=sc['all2']['new'];A=sc['all2']['old'];N=reference['scores']['address']['basal_centered']['new']['no_write'];S=reference['scores']['address']['basal_centered']['new']['shuffled']
    def better(x,*ys):return x is not None and all(y is not None and x<.95*y for y in ys)
    g=dict(physical=reference['gates']['physical'],acquisition=all(better(P[k]['mse'],N[k]['mse'],S[k]['mse']) for k in groups),geometry=all(better(P[k]['mse'],sc['phase1']['new'][k]['mse'],sc['phase2']['new'][k]['mse']) for k in groups),retention=P['old']['mse']<=A['old']['mse']+.01,protected=drifts['address']['all2']<=1e-9,swapped=better(swap['all2']['swapped']['mse'],swap['all2']['lexical']['mse'],reference['swaps']['basal_centered']['no_write']['swapped']['mse']))
    return dict(seed=m['seed'],discovery=m['seed'] in (23001,23003),new_physical_ticks=0,scores=scores,swaps=swap,drifts=drifts,steps=steps,gates=g,qualified=all(g.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['gates'],[(k,v['scores']['address'][k]['new']) for k in MODES]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
