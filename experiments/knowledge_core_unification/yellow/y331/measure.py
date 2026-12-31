"""Fixed current-source geometry diagnostic on exact Y330 archived chronology, not new native trajectories."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y330.audit import evaluate
from ..y323.operator import old_span,proposal
from ..y295.native import unpack
from ..y250.readout import metrics
from .geometry import feature
MODES=('raw','current','magnitude')
OPS=('local','protect','shuffled','no_write')
def measure(doc):
    reference=evaluate(doc);c=doc['capture'];m=c['manifest'];groups=m['groups'];labels={s:np.asarray(m['truth'][s]['target']) for s in m['subjects']};d=len(next(iter(labels.values())))
    scores={};swaps={};drifts={};geometry={};updates=0
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    for arm,ac in c['arms'].items():
        scores[arm]={};drifts[arm]={};geometry[arm]={}
        for mode in MODES:
            Ws={op:np.zeros((128,d),dtype=np.float64) for op in OPS};old=[];Q=None;drifts[arm][mode]=0.;scores[arm][mode]={};geometry[arm][mode]=dict(nonzero=0,exposures=0,carry_coordinates=0)
            def feat(r):
                if r['first'] is None:return None
                z=r['rows'][r['first']];raw=unpack(z['raw']);src=unpack(z['sources']);assert z['current_events']>0
                x=feature(raw,src,mode);g=geometry[arm][mode];g['exposures']+=1;g['nonzero']+=int(np.count_nonzero(x)) if x is not None else 0;g['carry_coordinates']+=int(np.count_nonzero((src==-2)&(x!=0))) if x is not None else 0
                return x
            def values(rows,swapped=False):
                v={op:{g:[] for g in groups} for op in OPS};lex={op:[] for op in OPS}
                for r in rows:
                    x=feat(r)
                    if x is None:continue
                    s=r['address_source'] if swapped else r['source'];g='old' if s in groups['old'] else 'new'
                    for op in OPS:
                        pred=x@Ws[op];v[op][g].append((labels[s],pred));lex[op].append((labels[r['source']],pred))
                return ({op:{g:summarise(z) for g,z in a.items()} for op,a in v.items()}, {op:dict(swapped=summarise(v[op]['old']+v[op]['new']),lexical=summarise(lex[op])) for op in OPS})
            for part in ('old','new'):
                ph=ac['phases'][part]
                for r in ph['training']:
                    x=feat(r)
                    if x is None:continue
                    s=r['source'];group=groups[part];shuffled=group[(group.index(s)+1)%len(group)]
                    for op in OPS[:-1]:
                        q=Q if part=='new' and op=='protect' else None;prev=Ws[op];new,receipt=proposal(prev,x,labels[shuffled if op=='shuffled' else s],q);Ws[op]=new;updates+=int(receipt['applied'])
                        if q is not None and q.size:
                            drift=float(np.max(abs(np.asarray(old)@(new-prev))));drifts[arm][mode]=max(drifts[arm][mode],drift);assert drift<=1e-9
                    if part=='old':old.append(x)
                if part=='old':Q=old_span(old)
                scores[arm][mode][part]=values(ph['read'])[0]
                if mode=='raw':
                    for op in OPS:
                        key='no_write' if op=='no_write' else 'mesh_'+op
                        np.testing.assert_array_equal(Ws[op],unpack(ph['operators'][key]))
                        for g in groups:
                            x=scores[arm][mode][part][op][g];y=reference['scores'][arm][part][key][g];assert x['count']==y['count'] and (x['mse']==y['mse'] or abs(x['mse']-y['mse'])<1e-14)
            if arm=='address':swaps[mode]=values(ac['swap'],True)[1]
    sc=scores['address'];P=sc['current']['new']['protect'];A=sc['current']['old']['protect'];S=sc['current']['new']['shuffled'];N=sc['current']['new']['no_write']
    def better(x,*ys):return x is not None and all(y is not None and x<.95*y for y in ys)
    g=dict(physical=sum(reference['physical_missing']['address'].values())==0,
           acquisition=all(better(P[k]['mse'],S[k]['mse'],N[k]['mse']) for k in groups),
           geometry=all(better(P[k]['mse'],sc['raw']['new']['protect'][k]['mse'],sc['magnitude']['new']['protect'][k]['mse']) for k in groups),
           retention=P['old']['mse'] is not None and A['old']['mse'] is not None and P['old']['mse']<=A['old']['mse']+.01,
           protected=drifts['address']['current']<=1e-9,
           swapped=better(swaps['current']['protect']['swapped']['mse'],swaps['current']['protect']['lexical']['mse'],swaps['current']['no_write']['swapped']['mse']))
    return dict(seed=m['seed'],physical_ticks_reused=reference['physical_ticks'],new_physical_ticks=0,updates=updates,reference_gates=reference['gates'],scores=scores,swaps=swaps,drifts=drifts,geometry=geometry,gates=g,qualified=all(g.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['gates'],[(k,v['scores']['address'][k]['new']['protect']) for k in MODES]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
