"""M49 disjoint HAPT physical training/held, native local branch teacher.
All arms same admitted observations and normalized afferent amplitude.
No direct Mesh writes, event/class labels never enter local update.
"""
from pathlib import Path
import argparse,json
from copy import deepcopy
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .real_sensor_patterns import patterns
from .local_dendritic_intervention import Receiver,interaction,pin,unit
from .branch_local_credit import physical_input,measured_voltage,train_branch,recode_tree

def run(seed,width,mode,events,users,n,centered):
    train,held,info=patterns(seed,width,mode,events,users,n)
    desc={k:v for k,v in info.items() if k not in ('perm','sign','router','owner')}
    desc.update(seed=seed,width=width,mode=mode,centered=centered,qualified=False)
    if not train or not held:return desc
    rngseed=seed+57000;perm=info['perm'];sign=info['sign']
    template=Receiver(width,rngseed,centered=centered);teacher=Receiver(width,rngseed,centered=centered)
    tree=teacher.trees[1];tree.w_syn[:,64:]=torch.randn(tree.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/tree.k)**.5)*(torch.arange(tree.k)[:,None]==tree.mask[64:][None,:])
    assert torch.equal(tree.w_syn[:,:64],template.trees[1].w_syn[:,:64])
    rows=train+held
    x=np.stack([interaction(r['cue'],r['bound']) for r in rows]);y=np.stack([interaction(r['cue'],r['sham']) for r in rows]);gram=float(np.max(abs(x@x.T-y@y.T)));assert gram<1e-10
    targets=[measured_voltage(tree,physical_input(r['cue'],r['teacher'])) for r in train];ticks=16
    truth=[teacher.episode(r['cue'],r['teacher'],ticks=ticks) for r in held];vh=[measured_voltage(tree,physical_input(r['cue'],r['teacher'])) for r in held]
    ts=np.stack([r['spikes'][:,1,0] for r in truth]);tm=np.stack([r['mesh'] for r in truth])
    # Contrasts across actions for same held person; labels used only in evaluation.
    pairs=[(i,j) for i,a in enumerate(held) for j,b in enumerate(held[:i]) if a['subject']==b['subject'] and a['activity']!=b['activity']]
    ii=np.array([i for i,j in pairs],int);jj=np.array([j for i,j in pairs],int)
    physical=len(held)*ticks;branch_ticks=len(train)+len(held);arms={}
    for arm in ('bound','flat','sham','aligned'):
        r=Receiver(width,rngseed,centered=centered)
        if arm=='aligned':r.trees[1]=recode_tree(r.trees[1],perm,sign)
        tr=r.trees[1];prefix=tr.w_syn[:,:64].clone();alpha=pin(tr.alpha);cascade=pin(tr.w_branch_cascade);initial=r.theta()
        def measure():
            nonlocal physical,branch_ticks
            vals=[measured_voltage(tr,physical_input(row['cue'],row[arm])) for row in held];branch_ticks+=len(vals)
            pred=[r.episode(row['cue'],row[arm],ticks=ticks) for row in held];physical+=len(held)*ticks
            s=np.stack([p['spikes'][:,1,0] for p in pred]);m=np.stack([p['mesh'] for p in pred])
            return dict(voltage_mse=float(np.mean([float((a-b).square().mean()) for a,b in zip(vals,vh)])),spike_hamming=float(np.mean(s!=ts)),mesh_mse=float(np.mean((m-tm)**2)),contrast_spike_mse=float(np.mean(((s[ii]-s[jj])-(ts[ii]-ts[jj]))**2)) if pairs else None,contrast_mesh_mse=float(np.mean(((m[ii]-m[jj])-(tm[ii]-tm[jj]))**2)) if pairs else None,teacher_distinct=int(sum(bool(np.any(a)) for a in ts[ii]-ts[jj])),student_distinct=int(sum(bool(np.any(a)) for a in s[ii]-s[jj])))
        before=measure();updates=0
        xs=[physical_input(row['cue'],row[arm]) for row in train]
        for epoch in range(12):
            for x0,y0 in zip(xs,targets):loss,u=train_branch(tr,x0,y0,eta=.005);updates+=u;branch_ticks+=1
        after=measure();assert torch.equal(tr.w_syn[:,:64],prefix) and pin(tr.alpha)==alpha and pin(tr.w_branch_cascade)==cascade and initial[:5]==r.theta()[:5] and initial[8:]==r.theta()[8:]
        arms[arm]=dict(before=before,after=after,updated_elements=updates,last_train_loss=loss)
    assert n.initial==n.pins()
    desc.update(qualified=True,pairs=len(pairs),physical_ticks=physical,branch_ticks=branch_ticks,whole_gram_delta=gram,arms=arms,mean_direction_cosine={k:float(np.mean([unit(row[k])@unit(row['teacher']) for row in held])) for k in ('bound','flat','sham')})
    return desc
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1)
    events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed,width in ((49101,256),(49111,512)):
        n=Native(a.assets,seed)
        for mode in ('boundary_state','relative_motion'):
            for centered in (False,True):
                row=run(seed,width,mode,events,users,n,centered);rows.append(row);print(row,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual independent HAPT sensor teacher normalized afferents, participant-disjoint local branch training and held somatic events',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
