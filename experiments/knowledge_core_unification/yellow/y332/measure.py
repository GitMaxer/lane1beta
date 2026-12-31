"""Actual first-event compartment geometry and independent M; Y330 owner23001 discovery only."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y330.audit import evaluate
from ..y295.native import unpack
from ..y250.readout import metrics
from .geometry import feature,old_span,proposal
MODES=('basal_centered','basal_raw','spikes_centered')
OPS=('local','protect','shuffled','no_write')
def measure(doc):
    reference=evaluate(doc);c=doc['capture'];m=c['manifest'];groups=m['groups'];labels={s:np.asarray(m['truth'][s]['target']) for s in m['subjects']};d=len(next(iter(labels.values())))
    scores={};swaps={};drifts={};geometry={};updates=0;miss={}
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    for arm,ac in c['arms'].items():
        scores[arm]={};drifts[arm]={};geometry[arm]={};miss[arm]={}
        for mode in MODES:
            Ws={op:np.zeros((256,d),dtype=np.float64) for op in OPS};old=[];Q=None;drifts[arm][mode]=0.;scores[arm][mode]={};geometry[arm][mode]=dict(nonzero=0,exposures=0);history=[];miss[arm][mode]=0
            lane,transform=mode.split('_')
            def feat(r):
                if r['first'] is None:miss[arm][mode]+=1;return None
                z=r['rows'][r['first']];assert z['current_events']>0;x=feature(unpack(z['lanes'][lane]),transform);g=geometry[arm][mode];g['exposures']+=1
                if x is None:miss[arm][mode]+=1
                else:g['nonzero']+=int(np.count_nonzero(x))
                return x
            def values(rows,swapped=False):
                v={op:{g:[] for g in groups} for op in (*OPS,'nearest')};lex={op:[] for op in v}
                for r in rows:
                    x=feat(r)
                    if x is None:continue
                    s=r['address_source'] if swapped else r['source'];g='old' if s in groups['old'] else 'new'
                    for op in OPS:
                        pred=x@Ws[op];v[op][g].append((labels[s],pred));lex[op].append((labels[r['source']],pred))
                    if history:
                        _,j=max((float(x@v),i) for i,(v,_) in enumerate(history));pred=labels[history[j][1]]
                        v['nearest'][g].append((labels[s],pred));lex['nearest'].append((labels[r['source']],pred))
                return ({op:{g:summarise(z) for g,z in a.items()} for op,a in v.items()}, {op:dict(swapped=summarise(v[op]['old']+v[op]['new']),lexical=summarise(lex[op])) for op in v})
            for part in ('old','new'):
                ph=ac['phases'][part]
                for r in ph['training']:
                    x=feat(r)
                    if x is None:continue
                    s=r['source'];group=groups[part];shuffled=group[(group.index(s)+1)%len(group)]
                    for op in OPS[:-1]:
                        q=Q if part=='new' and op=='protect' else None;prev=Ws[op];new,applied=proposal(prev,x,labels[shuffled if op=='shuffled' else s],q);Ws[op]=new;updates+=int(applied)
                        if q is not None and q.size:
                            drift=float(np.max(abs(np.asarray(old)@(new-prev))));drifts[arm][mode]=max(drifts[arm][mode],drift);assert drift<=1e-9
                    if part=='old':old.append(x)
                    history.append((x,s))
                if part=='old':Q=old_span(old,256)
                scores[arm][mode][part]=values(ph['read'])[0]
            if arm=='address':swaps[mode]=values(ac['swap'],True)[1]
    sc=scores['address'];P=sc['basal_centered']['new']['protect'];A=sc['basal_centered']['old']['protect'];S=sc['basal_centered']['new']['shuffled'];N=sc['basal_centered']['new']['no_write']
    def better(x,*ys,factor=.95):return x is not None and all(y is not None and x<factor*y for y in ys)
    g=dict(physical=sum(reference['physical_missing']['address'].values())==0 and miss['address']['basal_centered']==0,
           acquisition=all(better(P[k]['mse'],S[k]['mse'],N[k]['mse']) for k in groups),
           geometry=all(better(P[k]['mse'],reference['scores']['address']['new']['mesh_protect'][k]['mse'],sc['spikes_centered']['new']['protect'][k]['mse']) for k in groups),
           contrast=all(better(P[k]['mse'],*[scores[a]['basal_centered']['new']['protect'][k]['mse'] for a in ('off','sham')],factor=1.) for k in groups),
           retention=P['old']['mse'] is not None and A['old']['mse'] is not None and P['old']['mse']<=A['old']['mse']+.01,
           protected=drifts['address']['basal_centered']<=1e-9,
           swapped=better(swaps['basal_centered']['protect']['swapped']['mse'],swaps['basal_centered']['protect']['lexical']['mse'],swaps['basal_centered']['no_write']['swapped']['mse']))
    return dict(seed=m['seed'],discovery=m['seed']==23001,physical_ticks_reused=reference['physical_ticks'],new_physical_ticks=0,updates=updates,reference_gates=reference['gates'],scores=scores,swaps=swaps,drifts=drifts,geometry=geometry,missing=miss,gates=g,qualified=all(g.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['gates'],[(k,v['scores']['address'][k]['new']['protect']) for k in MODES],v['swaps']['basal_centered']['protect']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
