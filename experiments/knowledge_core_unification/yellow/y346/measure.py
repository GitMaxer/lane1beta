"""Actual paired context geometry chart, no teacher values in chart fit."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y340.audit import evaluate
from ..y340.relation import world,key,centered,transform
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y250.readout import target,metrics
from ..y295.native import unpack
from ..y332.geometry import old_span
from ..y343.normalize import normalize
from ..y344.project import project
from .chart import fit,apply
def measure(doc):
    base=evaluate(doc);c=doc['capture'];m=c['manifest'];seed=m['seed'];body,*_=world(seed);groups=m['groups'];result={}
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    for arm,ac in c['arms'].items():
        M=unpack(ac['operator']);T=ac['transform'];features=[];pairsA={};pairsB={}
        def feat(r):
            if r['first'] is None:return None
            return centered(unpack(r['rows'][r['first']]['lanes']['basal']),seed,arm,r['context'])
        for r in ac['trainA']:
            u=feat(r)
            if u is not None:
                features.append(u)
                if r['source'] in groups['paired']:pairsA.setdefault(r['source'],[]).append(u)
        for r in ac['trainB']:
            u=feat(r)
            if u is not None:pairsB.setdefault(r['source'],[]).append(u)
        Q=old_span(features,256);assert np.max(abs(M-Q@(Q.T@M)))<=1e-9
        modes=('mean','ridge','wrong');charts={}
        if all(len(pairsA.get(s,()))==len(pairsB.get(s,()))==2 for s in groups['paired']):
            A=np.stack([np.mean(pairsA[s],axis=0) for s in groups['paired']]);B=np.stack([np.mean(pairsB[s],axis=0) for s in groups['paired']]);charts={k:fit(A,B,k) for k in modes}
        vals={k:[] for k in ('unaligned','mean','ridge','wrong','mean_no_gain','ridge_no_gain','wrong_no_gain')};rhos={k:[] for k in ('unaligned',*modes)};ref={k:0 for k in rhos}
        for r in ac['read']:
            if r['context']!='B' or r['source'] not in groups['held'] or T is None:continue
            u=feat(r)
            if u is None:continue
            y=target(factual(body,_probe(key(r['source'],'B'))).paired)
            for k,x in [('unaligned',u),*((k,apply(u,v)) for k,v in charts.items())]:
                if x is None:ref[k]+=1;continue
                if k!='unaligned':vals[k+'_no_gain'].append((y,project(transform(x@M,T))))
                q,rho=normalize(x,M,Q);rhos[k].append(rho)
                if q is None:ref[k]+=1;continue
                vals[k].append((y,project(transform(q,T))))
        result[arm]=dict(scores={k:summarise(v) for k,v in vals.items()},rho={k:dict(min=min(v),mean=float(np.mean(v)),max=max(v)) if v else None for k,v in rhos.items()},refused=ref,pairs=len(charts)>0)
    f=result['factor']['scores'];P=f['ridge']
    def better(x,*ys):return x is not None and all(y is not None and x<.95*y for y in ys)
    g=dict(physical=P['count']==16 and result['factor']['refused']['ridge']==0 and result['factor']['pairs'],composition=better(P['mse'],f['unaligned']['mse'],f['mean']['mse'],f['wrong']['mse'],result['full']['scores']['ridge']['mse'],result['sham']['scores']['ridge']['mse']),presence=P['mse'] is not None and P['mask_balanced_accuracy']>=.90)
    return dict(seed=seed,discovery=seed in (23401,23403),new_physical_ticks=0,source_gates=base['gates'],scores=result,gates=g,qualified=all(g.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['gates'],v['scores']['factor']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
