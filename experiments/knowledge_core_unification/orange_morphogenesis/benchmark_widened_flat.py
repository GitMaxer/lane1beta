"""M31 actual small Flat with widened dendritic afferents only (not compressed
back to 64D). Source-qualified numeric native 64D cue stays unchanged at stock
router and direct FF input. True same-cue M-only correction, matched whole-Gram
sham and stock/revoke exact bypass. Frozen random extra afferents, no claim of
learned semantic superiority, no production activation.
"""
from pathlib import Path
import argparse,json,random
from hashlib import sha256
import numpy as np
import torch
from .revision_intervention import Owner,Pair
from .intervention_geometry import Observation
from .cue_intervention import CueObservation,fit
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit,pin
from .widened_dendrite import WidenedDendrite
from ziwago.organism.trainer_handoff import data_sha256


def patterns(seed,width,n):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.03/np.sqrt(width),width);g=f'm:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    owner=Owner(width);fr=[r for i in range(6) for s in (-1,1) for r in source(i,4,s=s)];cr=[r for i in range(6) for s in (-1,1) for r in source(i,3,s=s)];rng.shuffle(fr);rng.shuffle(cr);owner=owner.acquire(fr,cr,expected_digest=owner.digest())
    for key,(i,s,m) in specs.items():owner=owner.bind(key,source(i,4,key,s,m),source(i,4,key,s,m),expected_digest=owner.digest())
    pin0=owner.digest();names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','held'))};cache={}
    def cue(key,part):
        if key not in cache:cache[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(cache[key]+.25*nu)))
    f=[];c=[];j=0
    for k in specs:
        for _ in range(4):j+=1;f.append(CueObservation(f'cue-f:{j}',cue(k,'fit'),k));c.append(CueObservation(f'cue-c:{j}',cue(k,'cal'),k))
    for w in UNKNOWN:j+=1;c.append(CueObservation(f'cue-c:{j}',cue(tuple(n.ids(w)),'cal'),None))
    router=fit(owner,f,c,expected_owner=pin0);rp=router.digest();rows=[]
    for index,key in enumerate(specs):
        if index%6:continue
        i,s,m=specs[key];x=cue(key,'held');a=router.read(owner,(x,),expected_owner=pin0,expected_digest=rp)
        fresh=owner.bind(key,source(i,4,key,-s,m),source(i,4,key,-s,m),expected_digest=pin0,correction=True);re=router.refresh(owner,fresh,expected_old=pin0,expected_new=fresh.digest(),expected_digest=rp);b=re.read(fresh,(x,),expected_owner=fresh.digest(),expected_digest=re.digest())
        if a.vector is None or b.vector is None or router.route(x)!=key:continue
        assert np.dot(a.vector,b.vector)<0 and re.theta()==router.theta()
        alias=next(v for v in fresh.active_aliases() if v.key==key);source_pin=alias.evidence[0];group=next(g for g,p in fresh.inventory if p==source_pin);rev=fresh.revoke(group,expected_digest=fresh.digest());rr=re.refresh(fresh,rev,expected_old=fresh.digest(),expected_new=rev.digest(),expected_digest=re.digest());denied=rr.read(rev,(x,),expected_owner=rev.digest(),expected_digest=rr.digest());assert denied.vector is None
        rows.append((np.asarray(x),unit(a.vector),unit(b.vector)))
    assert n.initial==n.pins();return rows


def native(core,seed,width,rows):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
        assert digest()==root
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));rng=np.random.default_rng(seed+311091);perm=rng.permutation(width);signs=rng.choice((-1.,1.),size=width)
    sham=lambda z:z[perm]*signs
    a=np.stack([np.concatenate((x,z)) for x,u,v in rows for z in (u,v)]);b=np.stack([np.concatenate((x,sham(z))) for x,u,v in rows for z in (u,v)]);gram=float(np.max(abs(a@a.T-b@b.T)));assert gram<1e-10
    ticks=8;total=0
    def arr(t):return t.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    def run(x,z=None,gain=.75):
        nonlocal total
        restore();theta=[]
        if z is not None:
            for i,c in enumerate(columns):
                c.dendrite=WidenedDendrite(c.dendrite,torch.as_tensor(z,dtype=c.dendrite.w_syn.dtype),seed=seed+31231+i,gain=gain);theta.append(tuple(pin(getattr(c.dendrite,k)) for k in ('mask','w_syn','alpha','w_branch_cascade','w_apical_gate')));assert c.dendrite.d==64+width
        result={k:[] for k in ('router','gate','spikes','mesh','l5')};x=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        for t in range(ticks):
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            for k,v in (('router',f.router_input),('gate',out.gating_weights),('spikes',out.zone_spikes),('mesh',out.mesh_activity),('l5',out.combined_l5_drive)):result[k].append(arr(v))
        if z is not None:assert theta==[tuple(pin(getattr(c.dendrite,k)) for k in ('mask','w_syn','alpha','w_branch_cascade','w_apical_gate')) for c in columns]
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+ticks,start[1]+ticks);total+=ticks
        return {k:np.stack(v) for k,v in result.items()}
    try:
        collected={};stock_records=[]
        for x,u,v in rows:
            p=run(x);q=run(x);assert all(np.array_equal(p[k],q[k]) for k in p);stock_records.append(p)
        for gain in (.75,2.):
            arms={}
            for mode in ('bound','sham'):
                metrics={k:[] for k in ('router','gate','spikes','mesh','l5')};first_equal=0;eventful=0
                for x,u,v in rows:
                    p=run(x,u if mode=='bound' else sham(u),gain);q=run(x,v if mode=='bound' else sham(v),gain)
                    first_equal+=int(np.array_equal(p['router'][0],q['router'][0]));eventful+=int(np.any(p['spikes']) and np.any(q['spikes']))
                    for k in metrics:metrics[k].append(float(np.linalg.norm(p[k]-q[k])))
                arms[mode]=dict(first_router_exact=first_equal,eventful_pairs=eventful,metrics={k:dict(distinct=int(sum(v>1e-8 for v in vals)),mean_delta=float(np.mean(vals))) for k,vals in metrics.items()})
            collected[str(gain)]=arms
        # Source revocation was checked by router before native runs. Refused
        # routes use stock branch, compare an independent re-run exact.
        denied=run(rows[0][0]);assert all(np.array_equal(denied[k],stock_records[0][k]) for k in denied)
        return dict(width=width,pairs=len(rows),whole_gram_delta=gram,physical_ticks=total,theta_frozen=True,rollback_exact=True,revocation_exact_stock=True,arms=collected)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out={}
    for seed,width in ((31101,256),(31111,512)):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);n=Native(a.assets,seed);rows=patterns(seed,width,n);assert len(rows)>=3
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=native(core,seed,width,rows);out[str(seed)]=r;print(seed,r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual complete small Flat physical cortical ticks, widened native dendrite-only afferent, no speech or training',assets=ASSETS,seeds=out),indent=2,sort_keys=True)+'\n')
