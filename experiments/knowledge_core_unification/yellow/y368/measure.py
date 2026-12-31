import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y295.native import unpack
from ..y250.readout import metrics,target
from ..y350.relation import world,key,centered,transform
from ..y332.geometry import old_span
from ..y334.secant import step
from ..y343.normalize import normalize
from ..y344.project import project
from ..y360.monotone import update

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,*_=world(seed);mem=Memory.acquire(body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['factor'];M=np.zeros((256,32));N=M.copy();xs=[];ys=[];oldinc=doseinc=0.;repairs=0;base_dose=candidate_dose=0.
    def observed(r):
        s,ctx=r['source'],r['context'];k=key(s,ctx);p,ps=qualified(mem,k);assert p==r['proof'] and canonical(ps)==canonical(r['pins'])
        z=r['rows'][r['first']];assert z['current_events']>0
        return centered(unpack(z['lanes']['basal']),seed,'factor',ctx),target(factual(body,_probe(k)).paired)
    for r in ac['trainA']:
        x,y=observed(r);assert r['context']=='A';np.testing.assert_array_equal(y,r['write']['teacher'])
        oldM=M;oldN=N;M,_=step(M,x,y,old_span(xs,256),2);N,v=update(N,x,y,xs,ys)
        base_dose+=float(np.linalg.norm(M-oldM));candidate_dose+=float(np.linalg.norm(N-oldN));oldinc=max(oldinc,v['old_increase']);doseinc=max(doseinc,v['dose_increase']);repairs+=v['repaired'];xs.append(x);ys.append(y)
    np.testing.assert_array_equal(M,unpack(ac['operator']));Q=old_span(xs,256)
    vals={ctx:{k:[] for k in ('reference','candidate','wrong_order')} for ctx in ('A','B','C','D','E')}
    for r in ac['read']:
        ctx=r['context'];x,y=observed(r)
        if ctx=='A':p=x@M;q=x@N
        else:
            d=unpack(ac['charts'][ctx]);z=x+d;z=z/np.linalg.norm(z)
            u,rho=normalize(z,M,Q);v,rho2=normalize(z,N,Q);assert rho==rho2 and u is not None and v is not None
            T=ac['transforms'][ctx];p=project(transform(u,T));q=project(transform(v,T))
            if ctx in ('D','E'):
                wrong=project(transform(v,ac['transforms']['E' if ctx=='D' else 'D']));vals[ctx]['wrong_order'].append((y,wrong))
        np.testing.assert_allclose(p,r['predictions']['native'],atol=1e-12,rtol=0.)
        vals[ctx]['reference'].append((y,p));vals[ctx]['candidate'].append((y,q))
    def summarise(rows):
        if not rows:return None
        a,b=zip(*rows);return dict(count=len(a),**metrics(np.stack(a),np.stack(b)))
    scores={ctx:{k:summarise(v) for k,v in vv.items()} for ctx,vv in vals.items()}
    gates=dict(physical=all(v['candidate']['count']==16 for v in scores.values()),old_error=oldinc<=1e-10,dose=doseinc<=1e-10,
        A_B_C=all(scores[k]['candidate']['mse']<=scores[k]['reference']['mse']+1e-12 for k in ('A','B','C')),
        ordered=all(scores[k]['candidate']['mse']<.95*scores[k]['reference']['mse'] and scores[k]['candidate']['mse']<.95*scores[k]['wrong_order']['mse'] for k in ('D','E')),
        presence=all(v['candidate']['mask_balanced_accuracy']>=v['reference']['mask_balanced_accuracy'] for v in scores.values()))
    return dict(seed=seed,source_updates=len(xs),repairs=repairs,max_old_error=oldinc,max_dose=doseinc,total_reference_dose=base_dose,total_candidate_dose=candidate_dose,scores=scores,gates=gates,qualified=all(gates.values()),new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['gates'],[(k,z['reference']['mse'],z['candidate']['mse']) for k,z in v['scores'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
