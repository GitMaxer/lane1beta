"""Small, deterministic FIT-only necessary joint feasibility diagnostic.
Choose first four compatible missing-event endpoint templates per stage
in physical receipt order; never use result to choose training arms.
"""
import numpy as np
from pair_local import observed
from phase_witness import bank,cross_phase_teacher
from joint_ball_bound import threshold_limits,cap_constraints,dual_bound

def templates(pairs,columns,limit=4):
    out=[];counts=dict(conflicting_desired=0,compatible_missing=0,templates=0,excluded=0,outer_witness=0)
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('context provenance')
    banks={}
    for z in range(columns):
        n=next((len(p['zones'][z][0]['margin']) for p in pairs if z in p['zones']),0);banks[z]=(bank(pairs,z,n),n)
    for i in range(0,len(pairs),2):
        a,b=pairs[i:i+2]
        for z in sorted(set(a['zones'])&set(b['zones'])):
            aa,bb=a['zones'][z],b['zones'][z];t,_,_=observed(*aa);p,_,_=observed(*bb);ctx=[observed(aa[k],bb[k])[0] for k in (0,1)]
            phases,n=banks[z];cross=cross_phase_teacher(phases,a['phase'],n)
            for j,ends in enumerate((aa,bb)):
                own,peer=(t,p) if j==0 else (p,t);local_conflict=own*peer<0;weak=np.where(local_conflict,0.,np.where(own==0,.5*peer,.5*own));cross0=np.where(local_conflict,0.,cross);weak=np.where(weak*cross0<0,0.,np.where(weak==0,.25*cross0,weak))
                for k,r in enumerate(ends):
                    desired=np.sign(weak)*(1 if k==0 else -1);protect=np.sign(ctx[k])*(1 if j==0 else -1);actual=np.asarray(r['spikes'])!=0;inv=r['inv'];valid=r['open']&inv['cert'];coef=inv['coef']
                    conflict=(desired*protect<0)&valid;counts['conflicting_desired']+=int(conflict.sum())
                    desired=np.where(conflict,0.,desired);missing=(((desired>0)&~actual)|((desired<0)&actual))&valid
                    counts['compatible_missing']+=int(missing.sum())
                    if not np.any(missing) or len(out)>=limit or coef<=1e-12:continue
                    sign=np.where(protect!=0,protect,desired)*valid
                    lo,hi,bad=threshold_limits(inv,sign)
                    if np.any(bad):
                        result=dict(excluded=True,reason='individual monotone envelope',lower=None,outer_witness=False,violation=None)
                    else:
                        A,B=cap_constraints(inv['base'],coef,inv['direction'],r['basis'],lo,hi)
                        result=dual_bound(A,B)
                    out.append(dict(phase=int(a['phase']),zone=int(z),endpoint=k,context=j,role_missing=int(missing.sum()),context_sign_constraints=int(np.count_nonzero(protect*valid)),all_sign_constraints=int(np.count_nonzero(sign)),**result))
    counts['templates']=len(out);counts['excluded']=sum(x['excluded'] for x in out);counts['outer_witness']=sum(x['outer_witness'] for x in out)
    return dict(counts=counts,templates=out,limit=limit)
