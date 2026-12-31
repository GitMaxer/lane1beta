"""Generator-only composed physical chart diagnostic on Y350 actual receipts."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y250.readout import target,metrics
from ..y295.native import unpack
from ..y332.geometry import old_span
from ..y343.normalize import normalize
from ..y344.project import project
from ..y350.audit import evaluate
from ..y350.relation import world,key,centered,transform
from .background import raw_center,fit,apply
def measure(doc):
    base=evaluate(doc);c=doc['capture'];m=c['manifest'];seed=m['seed'];body,*_=world(seed);groups=m['groups'];ac=c['arms']['factor'];T=ac['transforms'];M=unpack(ac['operator']);features=[];means={};ncal={}
    def basal(r):
        if r['first'] is None:return None
        return unpack(r['rows'][r['first']]['lanes']['basal'])
    for ctx,rows in [('A',ac['trainA']),('B',ac['other']['B']),('C',ac['other']['C'])]:
        raw=[]
        for r in rows:
            a=basal(r)
            if a is None:continue
            if ctx=='A':
                x=centered(a,seed,'factor','A')
                if x is not None:features.append(x)
            if r['source'] in groups['paired']:raw.append(raw_center(a,seed,ctx))
        ncal[ctx]=len(raw);means[ctx]=np.mean(raw,axis=0) if raw else None
    assert all(v==16 for v in ncal.values());n,res=fit(means['A'],means['B'],means['C'],seed);Q=old_span(features,256)
    vals={ctx:{k:[] for k in ('generator','A_only','wrong_correction','wrong_T','none')} for ctx in ('D','E')};rhos={k:[] for k in vals}
    for r in ac['read']:
        ctx=r['context']
        if ctx not in vals or T.get(ctx) is None:continue
        a=basal(r)
        if a is None:continue
        y=target(factual(body,_probe(key(r['source'],ctx))).paired)
        for k,x in (('generator',apply(a,n,seed,ctx)),('A_only',apply(a,means['A'],seed,ctx)),('wrong_correction',apply(a,n,seed,ctx,True)),('none',centered(a,seed,'factor',ctx))):
            if x is None:continue
            q,rho=normalize(x,M,Q)
            if k=='generator':rhos[ctx].append(rho)
            if q is None:continue
            vals[ctx][k].append((y,project(transform(q,T[ctx]))))
            if k=='generator':vals[ctx]['wrong_T'].append((y,project(transform(q,T['E' if ctx=='D' else 'D']))))
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    scores={ctx:{k:summarise(v) for k,v in a.items()} for ctx,a in vals.items()}
    for ctx in ('D','E'):
        for k in ('native','cold_chart','unaligned'):scores[ctx]['reference_'+k]=base['scores']['factor'][ctx][k]
    def better(x,*ys):return x is not None and all(y is not None and x<.95*y for y in ys)
    def good(ctx):
        v=scores[ctx];return better(v['generator']['mse'],v['reference_unaligned']['mse'],v['reference_cold_chart']['mse'],v['A_only']['mse'],v['wrong_correction']['mse'])
    g=dict(physical=all(scores[ctx]['generator']['count']==16 for ctx in vals),composition=all(good(ctx) for ctx in vals),presence=all(scores[ctx]['generator']['mse'] is not None and scores[ctx]['generator']['mask_balanced_accuracy']>=.90 for ctx in vals))
    return dict(seed=seed,discovery=seed==23801,new_physical_ticks=0,calibration_counts=ncal,generator_residual=res,rho={k:dict(min=min(v),mean=float(np.mean(v)),max=max(v)) for k,v in rhos.items()},scores=scores,gates=g,qualified=all(g.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['gates'],[(k,[(n,a['mse'],a['mask_balanced_accuracy']) for n,a in z.items()]) for k,z in v['scores'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
