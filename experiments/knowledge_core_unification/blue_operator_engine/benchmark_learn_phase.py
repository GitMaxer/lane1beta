"""Paired operator acquisition and held compositions, independent synthetic seeds."""
import json
from pathlib import Path
import numpy as np
from .learn_phase import acquire,relative_error
from .phasors import PhasePermutation,fit_phase_permutation

def run(seed,n,noise,law):
    r=np.random.default_rng(seed);d=12
    ops=[PhasePermutation(r.permutation(d),r.uniform(-np.pi,np.pi,d),1.) for _ in range(2)]
    def sample(k):return (r.normal(size=(k,d))+1j*r.normal(size=(k,d)))/np.sqrt(2)
    if law=='dense':
        dense=np.linalg.qr(sample(d))[0]
        target=[lambda x:x@dense,lambda x:ops[1].apply(x)]
    else:target=[op.apply for op in ops]
    train=[];cal=[];fits=[];controls=[]
    for i in range(2):
        x,c=sample(n),sample(16)
        y,cy=target[i](x)+noise*sample(n),target[i](c)
        a=acquire(x,y,c,cy)
        fits.append(a)
        phase=fit_phase_permutation(x,y,np.arange(d))
        # Strong unconstrained dense complex ridge, more stored parameters.
        ridge=np.linalg.solve(x.conj().T@x+.1*np.eye(d),x.conj().T@y)
        controls.append((phase,ridge))
        train.append(x);cal.append(c)
    z=sample(64);actual=target[1](target[0](z))
    res={'seed':seed,'fit':n,'noise':noise,'law':law,
         'status':[x.status for x in fits],'gap':[x.assignment_gap for x in fits],
         'cal_error':[x.calibration_error for x in fits],
         'permutation_matches':[int(np.sum(a.operator.permutation==op.permutation)) if a.operator else None for a,op in zip(fits,ops)],
         'phase_only_error':relative_error(actual,controls[1][0].apply(controls[0][0].apply(z))),
         'dense_error':relative_error(actual,z@controls[0][1]@controls[1][1])}
    if all(a.operator for a in fits):
        p,q=[a.operator for a in fits];pred=p.then(q).apply(z)
        res.update(learned_error=relative_error(actual,pred),
                   inverse_error=relative_error(z,p.then(q).inverse().apply(pred)),
                   order_gap=relative_error(pred,q.then(p).apply(z)))
    return res

def main():
    rows=[run(s,n,noise,law) for s in (12203,12211,12227,12239,12241,12251,12253,12263)
          for n in (4,8,16,32) for noise in (0.,.20,.50) for law in ('monomial','dense')]
    p=Path(__file__).with_name('learn_phase_evidence.json');p.write_text(json.dumps(rows,indent=2)+'\n')
    for law in ('monomial','dense'):
        for n in (4,8,16,32):
            for noise in (0.,.2,.5):
                group=[x for x in rows if x['law']==law and x['fit']==n and x['noise']==noise]
                qual=[x for x in group if 'learned_error' in x]
                print(law,n,noise,len(qual), '/', len(group),'learned',round(float(np.median([x['learned_error'] for x in qual])),4) if qual else None,
                      'dense',round(float(np.median([x['dense_error'] for x in group])),4))
if __name__=='__main__':main()
