"""Fixed valid-field projection on actual contextual predictions, no new ticks."""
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
from .project import project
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
        Q=old_span(features,256);assert np.max(abs(M-Q@(Q.T@M)))<=1e-9
        vals={k:[] for k in ('raw','raw_projected','gain','gain_projected','wrong_projected','no_T_projected','raw_basis_projected')};rhos=[];refused=checks=0
        def add(k,y,z):
            nonlocal checks
            p=project(z);assert float(np.sum((p-y)**2))<=float(np.sum((z-y)**2))+1e-10;checks+=1;vals[k].append((y,p))
        for r in ac['read']:
            if r['context']!='B' or r['source'] not in groups['held'] or r['first'] is None or T is None:continue
            s=r['source'];y=target(factual(body,_probe(key(s,'B'))).paired);a=unpack(r['rows'][r['first']]['lanes']['basal']);x=centered(a,seed,arm,'B');wrong=centered(a,seed,arm,'B',True);raw=centered(a,seed,'full','B')
            if x is None:continue
            z=transform(x@M,T);vals['raw'].append((y,z));add('raw_projected',y,z)
            q,rho=normalize(x,M,Q);rhos.append(rho)
            if q is None:refused+=1;continue
            z=transform(q,T);vals['gain'].append((y,z));add('gain_projected',y,z);add('no_T_projected',y,q)
            for k,f in (('wrong_projected',wrong),('raw_basis_projected',raw)):
                if f is None:continue
                q,_=normalize(f,M,Q)
                if q is not None:add(k,y,transform(q,T))
        scores={k:summarise(v) for k,v in vals.items()};assert scores['raw']['count']==base['scores'][arm]['B_held']['count'] and abs(scores['raw']['mse']-base['scores'][arm]['B_held']['mse'])<1e-14
        result[arm]=dict(scores=scores,rho=dict(min=min(rhos),mean=float(np.mean(rhos)),max=max(rhos)) if rhos else None,refused=refused,projection_contraction_checks=checks)
    f=result['factor']['scores'];P=f['gain_projected']
    def better(x,*ys):return x is not None and all(y is not None and x<.95*y for y in ys)
    g=dict(physical=P['count']==16 and result['factor']['refused']==0,composition=better(P['mse'],f['raw']['mse'],f['raw_projected']['mse'],result['full']['scores']['gain_projected']['mse'],result['sham']['scores']['gain_projected']['mse'],f['wrong_projected']['mse'],f['no_T_projected']['mse']),presence=P['mse'] is not None and P['mask_balanced_accuracy']>=.90)
    return dict(seed=seed,discovery=seed==23401,new_physical_ticks=0,source_gates=base['gates'],scores=result,gates=g,qualified=all(g.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['gates'],v['scores']['factor']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
