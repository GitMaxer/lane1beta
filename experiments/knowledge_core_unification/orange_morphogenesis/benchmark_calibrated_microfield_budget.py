"""M96 CAL-selected physical microfield recruitment, strict and approximate.
CAL-only conservative recruitment using bound on omitted local native
branch voltage. Exact spikes/mesh on CAL is a screen, not held guarantee.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .real_goal_sensor_patterns import patterns
from .benchmark_grouped_goal_field import GroupedReceiver
from .branch_local_credit import measured_voltage,train_branch
from .local_dendritic_intervention import interaction
from .adaptive_microfield_budget import bounds,select,execute

def run(seed,width,events,users,n):
    alltrain,held,info=patterns(seed,width,'standard',events,users,n);desc=dict(seed=seed,width=width,train_route=info['train'],held_route=info['held'])
    subjects=info['subjects']['train'];tr=[r for r in alltrain if r['subject'] in subjects[:3]];cal=[r for r in alltrain if r['subject'] in subjects[3:]]
    if not tr or not cal or not held:return dict(**desc,qualified=False)
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in tr],.90));groups=4;ticks=16;rngseed=seed+57000
    def afferent(r,k):return torch.from_numpy((12.*interaction(r['cue'],r[k],field_scale=scale)).astype(np.float32))[None,:]
    teacher=GroupedReceiver(width,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:]);teacher.group(groups)
    r=GroupedReceiver(width,rngseed);r.group(groups);tree=r.trees[1];tt=teacher.trees[1]
    y=[[measured_voltage(d,x) for d,x in zip(tt.groups,tt.split(afferent(row,'teacher')))] for row in tr];x=[tree.split(afferent(row,'bound')) for row in tr]
    for _ in range(12):
        for xx,yy in zip(x,y):
            for d,a,b in zip(tree.groups,xx,yy):train_branch(d,a,b,eta=.005)
    physical=0
    def full(rows):
        nonlocal physical
        out=[r.episode(row['cue'],row['bound'],ticks=ticks,field_scale=scale) for row in rows];physical+=len(rows)*ticks;return out
    def scores(rows):return [bounds(tree,afferent(row,'bound'),ticks=ticks) for row in rows]
    def runactive(rows,acts):
        nonlocal physical
        out=[execute(r,row['cue'],row['bound'],a,ticks=ticks,field_scale=scale) for row,a in zip(rows,acts)];physical+=len(rows)*ticks;return out
    def evaluate(ref,pred,acts):
        exact=sum(np.array_equal(a['spikes'],b['spikes']) and np.array_equal(a['mesh'],b['mesh']) for a,b in zip(ref,pred))
        return dict(exact=exact,n=len(ref),spike_hamming=float(np.mean([np.mean(a['spikes']!=b['spikes']) for a,b in zip(ref,pred)])),mesh_mse=float(np.mean([np.mean((a['mesh']-b['mesh'])**2) for a,b in zip(ref,pred)])),rich_active=int(sum(sum(a) for a in acts)),rich_total=groups*len(ref))
    cref=full(cal);cs=scores(cal);candidates=[]
    # Strictly bounded <=.25mV omitted branch target perturbation, and
    # exact actual CAL spikes/Mesh parity. No HELD threshold selection.
    for tol in np.r_[0.,np.unique(np.quantile(np.concatenate(cs),np.linspace(.1,.9,9)))]:
        a=[select(s,tol) for s in cs];pred=runactive(cal,a);v=evaluate(cref,pred,a);candidates.append(dict(tolerance=float(tol),**v))
    feasible=[v for v in candidates if v['exact']==len(cal)]
    best=min(feasible,key=lambda v:v['rich_active']) if feasible else dict(tolerance=0.,rich_active=groups*len(cal))
    approx=[v for v in candidates if v['spike_hamming']<=.001 and v['mesh_mse']<=1e-6];abest=min(approx,key=lambda v:v['rich_active']) if approx else best
    href=full(held);hs=scores(held);a=[select(s,best['tolerance']) for s in hs];pred=runactive(held,a);adaptive=evaluate(href,pred,a)
    aa=[select(s,abest['tolerance']) for s in hs];apred=runactive(held,aa);approximate=evaluate(href,apred,aa)
    top2=[np.isin(np.arange(groups),np.argsort(s)[-2:]) for s in hs];top=evaluate(href,runactive(held,top2),top2)
    truth=[teacher.episode(row['cue'],row['teacher'],ticks=ticks,field_scale=scale) for row in held];physical+=len(held)*ticks
    adaptive['teacher_hamming']=float(np.mean([np.mean(p['spikes']!=t['spikes']) for p,t in zip(pred,truth)]))
    adaptive['full_teacher_hamming']=float(np.mean([np.mean(p['spikes']!=t['spikes']) for p,t in zip(href,truth)]));approximate['teacher_hamming']=float(np.mean([np.mean(p['spikes']!=t['spikes']) for p,t in zip(apred,truth)]))
    assert n.initial==n.pins();return dict(**desc,qualified=True,train=len(tr),cal=len(cal),held=len(held),tolerance=best['tolerance'],cal_candidates=candidates,adaptive=adaptive,approx_tolerance=abest['tolerance'],approximate=approximate,fixed_top2=top,physical_ticks=physical,branch_training_ticks=groups*len(tr)*13)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed,width in ((77101,256),(77111,512),(94101,256),(94111,512)):
        n=Native(a.assets,seed);r=run(seed,width,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='CAL quantile physical-bound ranked microfield budget, exact and separately approximate event quality policies, independent HELD; not exact guarantee or hardware energy',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
