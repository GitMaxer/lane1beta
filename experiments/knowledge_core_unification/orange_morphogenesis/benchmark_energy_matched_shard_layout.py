"""M95 energy-matched learned overlapping microfield routing, same fixed actual teacher
of rich afferent coordinates at equal slot budget. Independent TRAIN local
branch voltage correlation only. Genuine native soma and Mesh diagnostics.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .real_goal_sensor_patterns import patterns
from .local_dendritic_intervention import interaction,pin
from .branch_local_credit import measured_voltage,train_branch
from .benchmark_grouped_goal_field import GroupedReceiver
from .physical_shard_layout import score,allocate

def run(seed,width,events,users,n):
    train,held,info=patterns(seed,width,'standard',events,users,n);desc=dict(seed=seed,width=width,train=info['train'],held=info['held'])
    if not train or not held:return dict(**desc,qualified=False)
    rngseed=seed+57000;rng=np.random.default_rng(seed+93000);groups=4;b=width//groups
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in train],.90))
    def afferent(r,k):return torch.from_numpy((12.*interaction(r['cue'],r[k],field_scale=scale)).astype(np.float32))[None,:]
    teacher=GroupedReceiver(width,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:]);teacher.group(groups);tree=teacher.trees[1]
    def local(tree,row,k):return [measured_voltage(d,x) for d,x in zip(tree.groups,tree.split(afferent(row,k)))]
    targets=[local(tree,r,'teacher') for r in train];vh=[local(tree,r,'teacher') for r in held];ticks=16
    truth=[teacher.episode(r['cue'],r['teacher'],ticks=ticks,field_scale=scale) for r in held];ts=np.stack([r['spikes'][:,1,0] for r in truth]);tm=np.stack([r['mesh'] for r in truth])
    pairs=[(i,j) for i,a in enumerate(held) for j,b in enumerate(held[:i]) if a['subject']==b['subject'] and a['goal']==b['goal'] and a['actual_before']!=b['actual_before']]
    if not pairs:return dict(**desc,qualified=False)
    assert all(np.array_equal(held[i]['cue'],held[j]['cue']) for i,j in pairs)
    ii=np.array([i for i,j in pairs]);jj=np.array([j for i,j in pairs]);physical=len(held)*ticks;branch_ticks=groups*(len(train)+len(held));out={}
    X=np.stack([afferent(r,'bound').numpy().ravel()[64:] for r in train]);Y=np.stack([np.stack([v.numpy().ravel() for v in row]) for row in targets],axis=1);s=score(X,Y)
    overlap=allocate(s,overlap=True);shuffle=rng.permutation(width);layouts={'contiguous':np.arange(width).reshape(groups,b),'learned_overlap':overlap,'learned_overlap_matched':overlap,'shuffled_overlap_matched':shuffle[overlap]}
    for layout,ix in layouts.items():
        result={}
        for arm in ('bound','flat'):
            r=GroupedReceiver(width,rngseed);r.group(groups);t=r.trees[1]
            # Coordinate selection before local synaptic input. Identical
            # original physical slots, same count, no amplitude renorm.
            t.shards=[torch.as_tensor(row+64,dtype=torch.long) for row in ix];t.match_energy=layout.endswith('_matched')
            fixed=[(d.w_syn[:,:64].clone(),pin(d.alpha),pin(d.w_branch_cascade)) for d in t.groups]
            def measure():
                nonlocal physical,branch_ticks
                vals=[local(t,row,arm) for row in held];branch_ticks+=groups*len(vals)
                pred=[r.episode(row['cue'],row[arm],ticks=ticks,field_scale=scale) for row in held];physical+=len(held)*ticks
                p=np.stack([v['spikes'][:,1,0] for v in pred]);m=np.stack([v['mesh'] for v in pred]);sd=p[ii]-p[jj];td=ts[ii]-ts[jj];md=m[ii]-m[jj];tmd=tm[ii]-tm[jj]
                return dict(voltage_mse=float(np.mean([float((a-b).square().mean()) for aa,bb in zip(vals,vh) for a,b in zip(aa,bb)])),spike_hamming=float(np.mean(p!=ts)),mesh_mse=float(np.mean((m-tm)**2)),contrast_spike_mse=float(np.mean((sd-td)**2)),contrast_mesh_mse=float(np.mean((md-tmd)**2)),teacher_distinct=int(sum(bool(np.any(a)) for a in td)),student_distinct=int(sum(bool(np.any(a)) for a in sd)))
            before=measure();xs=[t.split(afferent(row,arm)) for row in train]
            for epoch in range(12):
                for xx,yy in zip(xs,targets):
                    for d,x,y in zip(t.groups,xx,yy):train_branch(d,x,y,eta=.005);branch_ticks+=1
            after=measure();assert all(torch.equal(d.w_syn[:,:64],old) and pin(d.alpha)==a and pin(d.w_branch_cascade)==c for d,(old,a,c) in zip(t.groups,fixed))
            all_sq=float(np.mean([sum(float((v[:,64:]**2).sum()) for v in t.split(afferent(row,arm))) for row in held]))
            result[arm]=dict(before=before,after=after,held_rich_input_squared=all_sq)
        out[layout]=dict(unique_axes=len(set(ix.ravel())),slots=int(ix.size*tree.k),fit_score=float(sum(s[g,j] for g,row in enumerate(ix) for j in row)),arms=result)
    assert n.initial==n.pins();return dict(**desc,qualified=True,pairs=len(pairs),physical_ticks=physical,branch_ticks=branch_ticks,layouts=out)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed,width in ((77101,256),(77111,512),(93101,256),(93111,512)):
        n=Native(a.assets,seed);r=run(seed,width,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same fixed actual grouped teacher, matched total rich input square and equal slots, learned vs shuffled overlap control, native local events',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
