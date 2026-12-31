"""M87 equal rich slot budget, shared vs sharded actual local native
dendritic microfields and independently measured raw physical teacher.
Same goal cue/different context, actual somatic spikes and Mesh diagnostic.
Teacher physical path is mode-specific; not same target across structures.
"""
from pathlib import Path
import argparse,json
from copy import deepcopy
import numpy as np
import torch
from ziwago.core.dendrite import DendriticTree
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .real_goal_sensor_patterns import patterns
from .local_dendritic_intervention import Receiver,interaction,pin,unit
from .branch_local_credit import measured_voltage,train_branch,recode_tree
from .grouped_dendritic_field import GroupedDendrites
# Use actual imports from existing receiver for exact implementation path.
class GroupedReceiver(Receiver):
    def group(self,count):self.trees[1]=GroupedDendrites(self.trees[1],count);self.reset()
    def theta(self):
        if not isinstance(self.trees[1],GroupedDendrites):return super().theta()
        return tuple(pin(getattr(self.trees[0],k)) for k in ('mask','w_syn','alpha','w_branch_cascade','w_apical_gate'))+self.trees[1].theta()+tuple(pin(getattr(self.mesh,k)) for k in ('zone_targets','zone_connection_weights','recurrent_targets','recurrent_connection_weights'))

def run(seed,width,events,users,n,groups):
    train,held,info=patterns(seed,width,'standard',events,users,n);desc=dict(seed=seed,width=width,groups=groups,train=info['train'],held=info['held'])
    if not train or not held:return dict(**desc,qualified=False)
    rngseed=seed+57000;rng=np.random.default_rng(seed+87000);block=width//4;perm=np.concatenate([i+rng.permutation(block) for i in range(0,width,block)]);sign=rng.choice((-1.,1.),size=width)
    for r in train+held:r['sham']=r['bound'][perm]*sign;r['aligned']=r['sham']
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in train],.90))
    def afferent(r,k):return torch.from_numpy((12.*interaction(r['cue'],r[k],field_scale=scale)).astype(np.float32))[None,:]
    teacher=GroupedReceiver(width,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:])
    teacher.group(groups);tree=teacher.trees[1]
    def local(tree,row,k):return [measured_voltage(d,x) for d,x in zip(tree.groups,tree.split(afferent(row,k)))]
    targets=[local(tree,r,'teacher') for r in train];vh=[local(tree,r,'teacher') for r in held];ticks=16
    truth=[teacher.episode(r['cue'],r['teacher'],ticks=ticks,field_scale=scale) for r in held];ts=np.stack([r['spikes'][:,1,0] for r in truth]);tm=np.stack([r['mesh'] for r in truth])
    pairs=[(i,j) for i,a in enumerate(held) for j,b in enumerate(held[:i]) if a['subject']==b['subject'] and a['goal']==b['goal'] and a['actual_before']!=b['actual_before']]
    if not pairs:return dict(**desc,qualified=False)
    assert all(np.array_equal(held[i]['cue'],held[j]['cue']) for i,j in pairs)
    ii=np.array([i for i,j in pairs]);jj=np.array([j for i,j in pairs]);physical=len(held)*ticks;branch_ticks=groups*(len(train)+len(held));arms={}
    for arm in ('bound','flat','sham','aligned','target_only'):
        r=GroupedReceiver(width,rngseed);r.group(groups);t=r.trees[1];nw=width//groups
        if arm=='aligned':
            t.groups=[recode_tree(d,perm[g*nw:(g+1)*nw]-g*nw,sign[g*nw:(g+1)*nw]) for g,d in enumerate(t.groups)]
        fixed=[(d.w_syn[:,:64].clone(),pin(d.alpha),pin(d.w_branch_cascade)) for d in t.groups]
        def measure():
            nonlocal physical,branch_ticks
            vals=[local(t,row,arm) for row in held];branch_ticks+=groups*len(held)
            pred=[r.episode(row['cue'],row[arm],ticks=ticks,field_scale=scale) for row in held];physical+=len(held)*ticks
            s=np.stack([p['spikes'][:,1,0] for p in pred]);m=np.stack([p['mesh'] for p in pred]);sd=s[ii]-s[jj];td=ts[ii]-ts[jj];md=m[ii]-m[jj];tmd=tm[ii]-tm[jj]
            return dict(voltage_mse=float(np.mean([float((a-b).square().mean()) for aa,bb in zip(vals,vh) for a,b in zip(aa,bb)])),spike_hamming=float(np.mean(s!=ts)),mesh_mse=float(np.mean((m-tm)**2)),contrast_spike_mse=float(np.mean((sd-td)**2)),contrast_mesh_mse=float(np.mean((md-tmd)**2)),teacher_distinct=int(sum(bool(np.any(a)) for a in td)),student_distinct=int(sum(bool(np.any(a)) for a in sd)))
        before=measure();updates=0
        xs=[t.split(afferent(row,arm)) for row in train]
        for epoch in range(12):
            for xx,yy in zip(xs,targets):
                for d,x,y in zip(t.groups,xx,yy):loss,u=train_branch(d,x,y,eta=.005);updates+=u;branch_ticks+=1
        after=measure()
        assert all(torch.equal(d.w_syn[:,:64],old) and pin(d.alpha)==a and pin(d.w_branch_cascade)==c for d,(old,a,c) in zip(t.groups,fixed))
        arms[arm]=dict(before=before,after=after,updated_elements=updates)
    teacher_v=np.stack([np.concatenate([a.numpy().ravel() for a in row]) for row in vh]);tc=teacher_v[ii]-teacher_v[jj]
    rank=int(np.linalg.matrix_rank(tc,tol=1e-5));assert tree.syn_slots()==width*tree.k
    assert n.initial==n.pins();return dict(**desc,qualified=True,pairs=len(pairs),physical_ticks=physical,branch_ticks=branch_ticks,rich_slots=tree.syn_slots(),teacher_voltage_contrast_rank=rank,arms=arms)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed,width in ((77101,256),(77111,512),(87101,256),(87111,512)):
        n=Native(a.assets,seed)
        for groups in (1,4):
            r=run(seed,width,events,users,n,groups);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same total rich coordinates and K*D slots, grouped vs shared local native dendritic route, actual measured HAPT teacher, no direct Mesh readout',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
