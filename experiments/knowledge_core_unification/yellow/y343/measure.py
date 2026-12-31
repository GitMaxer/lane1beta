"""Fixed learned-span gain replay on actual Y340 receipts, without new native ticks."""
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
from .normalize import normalize
def measure(doc):
    base=evaluate(doc);c=doc['capture'];m=c['manifest'];seed=m['seed'];body,*_=world(seed);groups=m['groups'];result={}
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    for arm,ac in c['arms'].items():
        M=unpack(ac['operator']);T=ac['transform'];features=[]
        for r in ac['trainA']:
            if r['first'] is None:continue
            u=centered(unpack(r['rows'][r['first']]['lanes']['basal']),seed,arm,'A')
            if u is not None:features.append(u)
        Q=old_span(features,256);residual=float(np.max(abs(M-Q@(Q.T@M))));assert residual<=1e-9
        vals={k:[] for k in ('raw','gain','wrong','no_T','raw_basis')};rhos={k:[] for k in ('gain','wrong','raw_basis')};refused={k:0 for k in rhos}
        for r in ac['read']:
            if r['context']!='B' or r['source'] not in groups['held'] or r['first'] is None or T is None:continue
            z=r['rows'][r['first']];s=r['source'];y=target(factual(body,_probe(key(s,'B'))).paired);a=unpack(z['lanes']['basal']);x=centered(a,seed,arm,'B');wrong=centered(a,seed,arm,'B',True);raw=centered(a,seed,'full','B')
            if x is None:continue
            vals['raw'].append((y,transform(x@M,T)))
            for k,f in (('gain',x),('wrong',wrong),('raw_basis',raw)):
                if f is None:refused[k]+=1;continue
                q,rho=normalize(f,M,Q);rhos[k].append(rho)
                if q is None:refused[k]+=1;continue
                vals[k].append((y,transform(q,T)))
                if k=='gain':vals['no_T'].append((y,q))
        scores={k:summarise(v) for k,v in vals.items()};assert scores['raw']['count']==base['scores'][arm]['B_held']['count'] and abs(scores['raw']['mse']-base['scores'][arm]['B_held']['mse'])<1e-14
        result[arm]=dict(scores=scores,rho={k:dict(min=min(v),mean=float(np.mean(v)),max=max(v)) if v else None for k,v in rhos.items()},refused=refused,rank=Q.shape[1],M_span_residual=residual)
    P=result['factor']['scores']['gain'];f=result['factor']['scores']
    def better(x,*ys):return x is not None and all(y is not None and x<.95*y for y in ys)
    g=dict(physical=P['count']==16 and result['factor']['refused']['gain']==0,composition=better(P['mse'],f['raw']['mse'],result['full']['scores']['gain']['mse'],result['sham']['scores']['gain']['mse'],f['wrong']['mse'],f['no_T']['mse']),presence=P['mse'] is not None and P['mask_balanced_accuracy']>=.90)
    return dict(seed=seed,discovery=seed==23401,new_physical_ticks=0,source_gates=base['gates'],scores=result,gates=g,qualified=all(g.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['gates'],v['scores']['factor']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
