"""M29 local paired physical event credit; delayed branch evidence from actual
same-state exposures. Signed contrast error cancels common mode, does not mint
teacher class/axis labels. Never reads Mesh for learning, only somatic events.
"""
import numpy as np
import torch
from .local_dendritic_intervention import Receiver

@torch.no_grad()
def teach_pair(receiver,cue,fields,teacher,*,mode='contrast',ticks=16,eta=.005):
    if type(receiver)is not Receiver or mode not in ('absolute','contrast') or type(fields)is not tuple or len(fields)!=2 or type(teacher)is not tuple or len(teacher)!=2:raise ValueError('paired local credit inputs')
    if any(np.asarray(s).shape!=(ticks,receiver.n) or not np.isfinite(s).all() or not np.isin(s,(0.,1.)).all() for s in teacher):raise ValueError('actual binary somatic event receipt')
    if type(ticks)is not int or not 1<=ticks<=64:raise ValueError('bounded local credit horizon')
    theta=receiver.theta();runs=tuple(receiver.episode(cue,z,ticks=ticks,capture=True) for z in fields)
    if any(r['theta']!=theta for r in runs):raise RuntimeError('same-state theta receipt')
    # If two real exposures have identical numerical input, actual contrast
    # cannot be learned from it. Avoid tiny FP reduction drift of opposite
    # credits through the same afferents. Keep physical exposure budget.
    if mode=='contrast' and torch.equal(runs[0]['input'],runs[1]['input']):
        return dict(weight_change=False,learn=0.,physical_ticks=2*ticks,unidentifiable=True)
    x=torch.cat(tuple(r['input'] for r in runs),dim=0);trace=torch.zeros((2,receiver.n));updates=[]
    for t in range(ticks):
        target=torch.as_tensor(np.stack([s[t] for s in teacher]),dtype=torch.float32)
        observed=torch.as_tensor(np.stack([r['spikes'][t,1,0] for r in runs]),dtype=torch.float32)
        error=target-observed
        if mode=='contrast':
            # Equal-opposite local learning, average gradient of physical
            # difference errors, with no arbitrary changing neuron target.
            relative=(error[0]-error[1])*.5;error=torch.stack((relative,-relative))
        trace=.8*trace+.2*error
        branch=tuple(torch.cat(tuple(r['evidence'][t][j] for r in runs),dim=0) for j in (0,1))
        updates.append(receiver.trees[1].learn(error=trace,x_in=x,eta=eta,f_mod=1.,branch_evidence=branch))
    after=receiver.theta();assert theta[:5]==after[:5] and theta[5]==after[5] and theta[8:]==after[8:]
    return dict(weight_change=theta!=after,learn=float(sum(updates)),physical_ticks=2*ticks,unidentifiable=False)


def measure_pair(receiver,cue,fields,teacher,ticks):
    before=receiver.theta();r=[receiver.episode(cue,z,ticks=ticks) for z in fields];assert receiver.theta()==before
    s=np.stack([x['spikes'][:,1,0] for x in r]);m=np.stack([x['mesh'] for x in r]);ts=np.stack([x['spikes'][:,1,0] for x in teacher]);tm=np.stack([x['mesh'] for x in teacher])
    d=s[0]-s[1];t=ts[0]-ts[1];md=m[0]-m[1];td=tm[0]-tm[1]
    # Symmetric direct contrast MSE; no diagnostic classifier. Wrong sign or
    # unresponsive output increases loss. Teacher-receiver outputs only held eval.
    return dict(contrast_spike_mse=float(np.mean((d-t)**2)),contrast_mesh_mse=float(np.mean((md-td)**2)),
                common_spike_mse=float(np.mean(((s[0]+s[1]-ts[0]-ts[1])*.5)**2)),common_mesh_mse=float(np.mean(((m[0]+m[1]-tm[0]-tm[1])*.5)**2)),
                teacher_distinct=bool(np.any(t)),learner_distinct=bool(np.any(d)),teacher_mesh_distinct=bool(np.any(td)),learner_mesh_distinct=bool(np.any(md)),
                spike_alignment=float(np.sum(d*t)),teacher_spike_power=float(np.sum(t*t)),learner_spike_power=float(np.sum(d*d)))
