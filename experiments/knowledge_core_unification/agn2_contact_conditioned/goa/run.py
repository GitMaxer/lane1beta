"""Independent actual Tissue component experiment using native DendriticTree.step."""
import argparse,json,sys,itertools,hashlib,time,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
import numpy as np,torch
from blue_contact_native.native_contact import Tissue,contact_mask,arr,sha,unit
from blue_contact_native.upstream.agn import AGNEncoder
from blue_contact_native.upstream.contact_transport import ContactProjector
from goa import BranchGOA,Receipt,MODES,STRESS_MODES,ANGLE,UPDATE
T=8

def panel(seed):
    rng=np.random.default_rng(seed+101);codes=unit(rng.normal(size=(8,64))).astype(np.float32)
    keys=[(i,j,k) for i in range(8) for j in range(i+1,8) for k in range(8) if k not in (i,j)];rng.shuffle(keys)
    def expand(v):return [z for i,j,k in v for z in [(i,j,k),(j,i,k)]]
    return codes,{name:expand(keys[a:b]) for name,a,b in [('A',0,32),('B',32,64),('CAL',64,96),('HELD',96,136)]}

def source(seed,codes,keys):
    enc=AGNEncoder(seed+910);x=[];base=[]
    for key in keys:
        f=enc.encode(tuple(codes[i] for i in key));x.append(f.current);base.append(unit(codes[list(sorted(key))].sum(0)).astype(np.float32))
    return np.stack(x),np.stack(base)

def matched(chart,models,lanes,base,cap_dose=.25/np.sqrt(7)):
    mats={m:np.stack([chart.project(models[m].rotate(x),active=np.ones(7,bool),budget=64).branch_values for x in lanes]) for m in models}
    # Per branch common L2 dose across all arms; no amplification, equal active
    # support required, no role/target labels enter dose selection.
    norms=np.stack([np.linalg.norm(mats[m].astype(float),axis=2) for m in models]);cap=cap_dose;dose=np.minimum(np.min(norms,axis=0),cap)
    if np.any(dose<=1e-9):raise RuntimeError('zero branch dose')
    out={};measured={};supports={}
    for m in models:
        mat=mats[m].astype(float);n=np.linalg.norm(mat,axis=2);v=mat*(dose/n)[:,:,None]
        y=(base+v.sum(1).astype(np.float32)).astype(np.float32);delta=y-base;actual=delta[:,None,:]*chart.mask[None]
        out[m]=y;measured[m]=np.linalg.norm(actual.astype(float),axis=2);supports[m]=(np.count_nonzero(actual,axis=2)).tolist()
    err=float(np.max(np.ptp(np.stack(list(measured.values())),axis=0)))
    if err>1e-6 or any(supports[m]!=supports[next(iter(models))] for m in models):raise RuntimeError('unmatched dose/support')
    return out,dict(max_error=err,min_branch_dose=float(dose.min()),max_branch_dose=float(dose.max()),all_support=True)

@torch.no_grad()
def physics(seed,X):
    tissue=Tissue(seed,len(X));XX=torch.from_numpy(X.copy());traces={};W=sha(arr(tissue.tree.w_syn));activity=[];plateau=[]
    for t in range(T):
        _,r=tissue.tick(XX)
        for n,v in r.items():traces.setdefault(n,[]).append(v)
        activity.append(arr(tissue.tree.branch_v).mean(1));plateau.append(arr(tissue.tree._last_on).astype(bool).any(1))
    assert W==sha(arr(tissue.tree.w_syn))
    data={n:np.stack(v,axis=1) for n,v in traces.items()};data['branch_v']=np.stack(activity,axis=1);data['plateau']=np.stack(plateau,axis=1);return data

def settle(models,lanes,data,keys,tick):
    # Fit only previously measured baseline exposures, no held/CAL data.
    # Same branch evidence for all arms, so learning budget/source matched.
    gaps=np.abs(data['branch_v'][::2]-data['branch_v'][1::2]).mean(1)
    local_event=np.any(data['plateau'][::2]!=data['plateau'][1::2],axis=1)
    # Actual soma contrast shared by branches is logged separately; not used
    # as a branch-local credit signal. Do not invent a local event from voltage.
    soma_event=np.any(data['spikes'][::2]!=data['spikes'][1::2],axis=(1,2))
    for i,(d,e) in enumerate(zip(gaps,local_event)):
        tick+=1;r=Receipt(models['fixed'].owner,tick,lanes[2*i:2*i+2],str(keys[2*i]),d,e)
        for m in models.values():m.observe(r)
    counts={m:models[m].count.tolist() for m in MODES};eligible=models['fixed'].changes.tolist()
    # Match exact update support, including degenerate tangent abstentions.
    families=[('random','energy','structural')];event_family=tuple(m for m in MODES if m.startswith('event'))
    families.append(event_family);matched_updates={}
    for fam in families:
        allow=np.logical_and.reduce([models[m].eligible_rotations() for m in fam]);matched_updates['/'.join(fam)]=allow.tolist()
        for m in fam:models[m].settle_epoch(allow)
    models['fixed'].settle_epoch()
    return tick,dict(matched_updates=matched_updates,confirmed_local=local_event.sum(0).tolist(),eligible_changes=eligible,soma_contrast_pairs=int(soma_event.sum()),counts=counts,angles={m:models[m].theta.tolist() for m in MODES},samples=len(lanes)*T)

def score(data,keys,cal_data,cal_keys,return_pred=False):
    y=np.asarray(keys);c=np.asarray(cal_keys);out={};preds={}
    for field in ('raw','branch_v','g','spikes','mesh'):
        a=cal_data[field].reshape(len(c),-1).astype(float);v=data[field].reshape(len(y),-1).astype(float);mu=a.mean(0);a=unit(a-mu);v=unit(v-mu)
        prot=np.array([unit(np.array([a[c[:,r]==k].mean(0) if np.any(c[:,r]==k) else np.zeros(a.shape[1]) for k in range(8)])) for r in range(3)])
        pred=(np.einsum('md,rcd->mrc',v,prot)).argmax(-1);d=np.linalg.norm(v[::2]-v[1::2],axis=1)
        preds[field]=pred.copy();out[field]=dict(role_correct=int((pred==y).sum()),role_total=int(y.size),combo_exact=int(np.all(pred==y,axis=1).sum()),pairs=len(d),distinct_pairs=int((d>1e-7).sum()),median_pair_l2=float(np.median(d)),eventful=int(np.any(data[field].reshape(len(y),-1)!=0,axis=1).sum()),raw_nonzero=int(np.count_nonzero(data[field])),raw_pair_l2_median=float(np.median(np.linalg.norm(data[field][::2].reshape(len(y)//2,-1)-data[field][1::2].reshape(len(y)//2,-1),axis=1))))
    return (out,preds) if return_pred else out

def run(seed,scale=1.):
    global MODES
    if scale!=1.:MODES=STRESS_MODES
    torch.set_num_threads(1);torch.manual_seed(seed);codes,keys=panel(seed);t=Tissue(seed,1);mask=contact_mask(t.tree);chart=ContactProjector(mask,seed+21);w=arr(t.tree.w_syn);models={m:BranchGOA(chart,w,str(seed),m,seed+900) for m in MODES};sources={p:tuple(v*scale for v in source(seed,codes,k)) for p,k in keys.items()};metrics={};train=[];tick=0;calls=0;samples=0
    snapshots={}
    for stage in ('A','B'):
        lanes,base=sources[stage];X,d=matched(chart,models,lanes,base,cap_dose=.25*scale/np.sqrt(7));obs=physics(seed,X['fixed']);calls+=T;samples+=len(lanes)*T;tick,r=settle(models,lanes,obs,keys[stage],tick);train.append(dict(stage=stage,dose=d,**r));snapshots[stage]=copy.deepcopy(models)
    merged={f'{s}_{m}':snapshots[s][m] for s in snapshots for m in MODES};evaldata={};doses={}
    for split in ('A','CAL','HELD'):
        lanes,base=sources[split];X,d=matched(chart,merged,lanes,base,cap_dose=.25*scale/np.sqrt(7));doses[split]=d;evaldata[split]={m:physics(seed,X[m]) for m in merged};calls+=len(merged)*T;samples+=len(merged)*len(lanes)*T
    for stage in snapshots:
        metrics[stage]={}
        for m in MODES:
            tag=f'{stage}_{m}';metrics[stage][m]={s:score(evaldata[s][tag],keys[s],evaldata['CAL'][tag],keys['CAL']) for s in ('A','HELD')}
    retention={}
    for m in MODES:
        ca=evaldata['CAL'][f'A_{m}'];a,p0=score(evaldata['A'][f'A_{m}'],keys['A'],ca,keys['CAL'],True);b,p1=score(evaldata['A'][f'B_{m}'],keys['A'],ca,keys['CAL'],True);y=np.asarray(keys['A'])
        retention[m]={f:dict(old_correct=int((p0[f]==y).sum()),retained=int(((p0[f]==y)&(p1[f]==y)).sum()),new_correct=int((p1[f]==y).sum()),old_exact=int(np.all(p0[f]==y,axis=1).sum()),retained_exact=int((np.all(p0[f]==y,axis=1)&np.all(p1[f]==y,axis=1)).sum())) for f in p0}
    budgets={m:dict(initial_rotations=int(np.count_nonzero(snapshots['A'][m].theta)),later_rotations=int(np.count_nonzero(snapshots['B'][m].theta)),h_change_angle=[float(np.arccos(np.clip(u@v,-1.,1.))) if np.linalg.norm(u)>0 and np.linalg.norm(v)>0 else None for u,v in zip(snapshots['A'][m].h,snapshots['B'][m].h)]) for m in MODES}
    return dict(seed=seed,input_scale=scale,scope='actual DendriticTree and USNeuronPool component; same unchanged native W, no Flat receiver, synthetic AGN fields',train=train,metrics=metrics,retention=retention,matched_eval_doses=doses,orientation_budgets=budgets,component_step_calls=calls,component_sample_ticks=samples,mask_counts=mask.sum(1).tolist(),parameter_bytes=models['structural'].bytes,theta=ANGLE,update_angle=UPDATE,split_counts={s:len(v) for s,v in keys.items()},source_sha=sha(codes))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--scale',type=float,choices=(1.,8.,16.),default=1.);a=p.parse_args();a.output.write_text(json.dumps(run(a.seed,a.scale),indent=2,allow_nan=False))
