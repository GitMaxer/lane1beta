"""M35 actual small Flat with locally trained rich branch afferents. Preserve
native 64D cue and stock afferents; learn offline only masked additional
weights from actual local DendriticTree voltage (M33), freeze at physical read.
Matched code rotation, same independent raw teacher source, fixed topology and
recoding-aligned sham. No production activation, no decoder/answer target.
"""
from pathlib import Path
import argparse,json,random
from copy import deepcopy
import numpy as np
import torch
from .local_chart_revision import LocalChartOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .cue_intervention import CueObservation
from .cue_support import fit_support
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import measured_voltage,train_branch,recode_tree
from .widened_dendrite import WidenedDendrite
from ziwago.organism.trainer_handoff import data_sha256

GAIN=2.

def patterns(seed,width,n):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T;basis[3]=.97*basis[0]+np.sqrt(1-.97**2)*basis[3];basis[4]=.88*basis[1]+np.sqrt(1-.88**2)*basis[4]
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};keys=list(specs);counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.12/np.sqrt(width),width);g=f'm:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    owner=LocalChartOwner(width);flat={}
    for i in range(6):
        f=[r for s in (-1,1) for r in source(i,8,s=s)];c=[r for s in (-1,1) for r in source(i,4,s=s)];rng.shuffle(f);rng.shuffle(c);owner=owner.acquire(f,c,expected_digest=owner.digest())
        for k,(j,s,m) in specs.items():
            if i==j:
                f=source(i,8,k,s,m);c=source(i,8,k,s,m);flat[k]=np.mean([r.delta() for r in f],axis=0);owner=owner.bind(k,f,c,expected_digest=owner.digest())
    op=owner.digest();names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','train','held'))};cache={}
    def cue(key,part):
        if key not in cache:cache[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(cache[key]+.25*nu)))
    fr=[];cr=[];j=0
    for k in keys:
        for _ in range(4):j+=1;fr.append(CueObservation(f'cue-f:{j}',cue(k,'fit'),k));cr.append(CueObservation(f'cue-c:{j}',cue(k,'cal'),k))
    for w in UNKNOWN:j+=1;cr.append(CueObservation(f'cue-c:{j}',cue(tuple(n.ids(w)),'cal'),None))
    router=fit_support(owner,fr,cr,expected_owner=op);rp=router.digest();perm=rng.permutation(width);sign=rng.choice((-1.,1.),size=width);sham=lambda z:z[perm]*sign
    def get(ks,part,correction=False):
        points=tuple(cue(k,part) for k in ks);x=unit(np.sum(points,axis=0));a=router.read(owner,points,expected_owner=op,expected_digest=rp)
        if a.vector is None or any(router.route(v)!=k for v,k in zip(points,ks)):return None
        z=np.asarray(a.vector);d=sum((flat[k] for k in ks),np.zeros(width));t=sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in ks),np.zeros(width));row=dict(cue=x,bound=z,flat=d,sham=sham(z),aligned=sham(z),teacher=generate(t).delta())
        if correction:
            k=ks[0];i,s,m=specs[k];f=source(i,8,k,-s,m);c=source(i,8,k,-s,m);new=owner.bind(k,f,c,expected_digest=op,correction=True);re=router.refresh(owner,new,expected_old=op,expected_new=new.digest(),expected_digest=rp);b=re.read(new,points,expected_owner=new.digest(),expected_digest=re.digest())
            if b.vector is None:return None
            assert re.theta()==router.theta();zb=np.asarray(b.vector);row['correction']=dict(cue=x,bound=zb,flat=d-flat[k]+np.mean([r.delta() for r in f],axis=0),sham=sham(zb),aligned=sham(zb),teacher=generate(t-2*s*m*basis[i]).delta())
            alias=next(v for v in new.active_aliases() if v.key==k);grp=next(g for g,p in new.inventory if p==alias.evidence[0]);rev=new.revoke(grp,expected_digest=new.digest());rr=re.refresh(new,rev,expected_old=new.digest(),expected_new=rev.digest(),expected_digest=re.digest());assert rr.read(rev,points,expected_owner=rev.digest(),expected_digest=rr.digest()).vector is None
        return row
    ks0=[keys[j] for j in range(len(keys)) if j%4 in (0,2)];ks1=[k for k in keys if k not in ks0];train=[get((k,),'train') for k in ks0]+[get(tuple(ks0[int(j)] for j in rng.choice(len(ks0),2,replace=False)),'train') for _ in range(6)]
    held=[get((k,),'held',True) for k in ks1[::2]]+[get(tuple(ks1[int(j)] for j in rng.choice(len(ks1),2,replace=False)),'held',True) for _ in range(2)]
    return [r for r in train if r is not None],[r for r in held if r is not None],perm,sign


def raw_input(cue,z):return torch.from_numpy(np.concatenate((cue,GAIN*unit(z)*np.linalg.norm(cue))).astype(np.float32))[None,:]
def expanded(stock,width,seed):
    z=torch.ones(width);proto=WidenedDendrite(stock,z,seed=seed,gain=GAIN);out=deepcopy(stock);out.mask=proto.mask.clone();out.w_syn=proto.w_syn.clone();out.d=64+width;out._branch_mask_cache=None;out._branch_mask_key=None;return out

def native(core,seed,width,train,held,perm,sign,diagnostic=False,opponent=False):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));pairs=[p for r in held for p in (r,r['correction'])];branches=0;states={k:[] for k in ('teacher','bound0','bound','flat','sham','aligned')};voltage={k:[] for k in ('bound0','bound','flat','sham','aligned')}
    # Actual stock topology is copied to each local learning owner; no writes
    # to the live Flat before physical tick. Teacher extra weights independent.
    for cid,d in enumerate(stock):
        init=expanded(d,width,seed+35031+cid);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+35131+cid);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(width/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        targets=[measured_voltage(teacher,raw_input(r['cue'],r['teacher'])) for r in train];truth=[measured_voltage(teacher,raw_input(r['cue'],r['teacher'])) for r in pairs];branches+=len(train)+len(pairs)
        states['teacher'].append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
        for mode in ('bound0','bound','flat','sham','aligned'):
            tree=recode_tree(init,perm,sign) if mode=='aligned' else deepcopy(init);field='bound' if mode=='bound0' else mode
            if mode!='bound0':
                xs=[raw_input(r['cue'],r[field]) for r in train]
                for epoch in range(30):
                    for x,y in zip(xs,targets):train_branch(tree,x,y,eta=.02);branches+=1
            vals=[measured_voltage(tree,raw_input(r['cue'],r[field])) for r in pairs];branches+=len(vals);voltage[mode].append(float(np.mean([float((a-b).square().mean()) for a,b in zip(vals,truth)])))
            assert torch.equal(tree.w_syn[:,:64],d.w_syn) and torch.equal(tree.alpha,d.alpha);states[mode].append((tree.mask[64:].clone(),tree.w_syn[:,64:].clone()))
    assert digest()==root
    a=np.stack([raw_input(r['cue'],r['bound']).numpy().ravel().astype(float) for r in train+pairs]);b=np.stack([raw_input(r['cue'],r['sham']).numpy().ravel().astype(float) for r in train+pairs]);gram=float(np.max(abs(a@a.T-b@b.T)));assert gram<1e-5
    ticks=16;total=0
    def dendrite_pins(d):
        fields=('mask','w_syn','alpha','w_branch_cascade','w_apical_gate');trees=(d,d.plus,d.minus) if hasattr(d,'plus') else (d,)
        return tuple(pin(getattr(t,k)) for t in trees for k in fields)
    def run(row,mode,centered=False,opponent_mode=False):
        nonlocal total
        restore();theta=[];field='bound' if mode=='bound0' else mode
        if mode!='stock':
            for i,c in enumerate(columns):
                cls=WidenedDendrite
                if opponent_mode:
                    from .opponent_dendrite import OpponentDendrite
                    cls=OpponentDendrite
                c.dendrite=cls(c.dendrite,torch.as_tensor(row[field],dtype=c.dendrite.w_syn.dtype),seed=seed+35031+i,gain=GAIN,pretrained=states[mode][i])
                if centered:c.dendrite.center_basal_drive=True
                theta.append(dendrite_pins(c.dendrite))
        s=[];m=[];router=[];bv=[];ba=[];sv=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        for _ in range(ticks):
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1];s.append(out.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(out.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());router.append(f.router_input.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
            if diagnostic:
                bv.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));ba.append(np.concatenate([c.dendrite._last_branch_act.detach().float().cpu().numpy().ravel().copy() for c in columns]));sv.append(np.concatenate([c.pyr.v_s.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        if mode!='stock':assert theta==[dendrite_pins(c.dendrite) for c in columns]
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+ticks,start[1]+ticks);total+=ticks;result=(np.stack(s),np.stack(m),np.stack(router));return result+(np.stack(bv),np.stack(ba),np.stack(sv)) if diagnostic else result
    try:
        def evaluate(centered,opponent_mode=False):
            truth=[run(r,'teacher',centered,opponent_mode) for r in pairs];ts=np.stack([r[0] for r in truth]);tm=np.stack([r[1] for r in truth]);dt=ts[::2]-ts[1::2];dm=tm[::2]-tm[1::2];result={}
            for mode in ('bound0','bound','flat','sham','aligned','stock'):
                rows=[run(r,mode,centered,opponent_mode) for r in pairs];s=np.stack([r[0] for r in rows]);m=np.stack([r[1] for r in rows]);d=s[::2]-s[1::2];q=m[::2]-m[1::2]
                result[mode]=dict(spike_hamming=float(np.mean(s!=ts)),mesh_mse=float(np.mean((m-tm)**2)),contrast_spike_mse=float(np.mean((d-dt)**2)),contrast_mesh_mse=float(np.mean((q-dm)**2)),first_router_equal=sum(int(np.array_equal(a[2][0],b[2][0])) for a,b in zip(rows,truth)),student_distinct=sum(int(bool(np.any(a))) for a in d),teacher_distinct=sum(int(bool(np.any(a))) for a in dt),local_voltage_mse=float(np.mean(voltage[mode])) if mode in voltage else None)
                if diagnostic:
                    for i,k in ((3,'branch_v'),(4,'branch_act'),(5,'soma_v')):
                        x=np.stack([r[i] for r in rows]);y=np.stack([r[i] for r in truth]);xd=x[::2]-x[1::2];yd=y[::2]-y[1::2]
                        result[mode][k]=dict(teacher_contrast_rms=float(np.sqrt(np.mean(yd*yd))),student_contrast_rms=float(np.sqrt(np.mean(xd*xd))),contrast_error=float(np.mean((xd-yd)**2)))
            return result
        result=evaluate(False);centered_result=evaluate(True) if diagnostic else None;opponent_result=evaluate(False,True) if opponent else None
        a=run(pairs[0],'stock');b=run(pairs[0],'stock');assert all(np.array_equal(x,y) for x,y in zip(a,b));out=dict(width=width,train=len(train),held=len(held),physical_ticks=total,local_branch_ticks=branches,whole_gram_delta_float32=gram,rollback_exact=True,revocation_exact_stock=True,arms=result)
        if diagnostic:out['centered_arms']=centered_result
        if opponent:out['opponent_arms']=opponent_result
        return out
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out={}
    for seed,width in ((35101,256),(35111,512)):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);n=Native(a.assets,seed);tr,te,perm,sign=patterns(seed,width,n);assert len(tr)>=12 and len(te)>=4
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=native(core,seed,width,tr,te,perm,sign);out[str(seed)]=r;print(seed,r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual small Flat trained wider branch afferents from measured local voltage, held source M revisions and matched aligned sham',assets=ASSETS,seeds=out),indent=2,sort_keys=True)+'\n')
