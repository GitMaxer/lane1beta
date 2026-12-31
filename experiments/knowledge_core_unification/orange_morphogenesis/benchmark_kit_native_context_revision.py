"""M212 live explicit correction of context-bound actual KIT source\nmisassociation, same cue/context/Theta. Matched Gram controls with teacher\nactual independent measured motion view through same frozen weights.\n"""
import argparse,json,random,collections
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows,encode,physical
from .benchmark_kit_signed_operators import effect
from .benchmark_kit_local_effect_charts import pre
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit,pin
from .context_effect_memory import observe,ContextEffectMemory
from .context_effect_native_lease import begin,rebind
from .context_effect_revision import revise
from .intervention_geometry import _pin
from .live_field_lease import physical_image,equal_image
from .widened_dendrite import WidenedDendrite
from .benchmark_learned_flat import expanded
from .branch_local_credit import train_branch,measured_voltage
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));fit=set(groups[:int(.6*len(groups))]);fi=[i for i,r in enumerate(rs) if r['group'] in fit];he=[i for i,r in enumerate(rs) if r['group'] not in fit]
    x=np.stack([r['p0'] for r in rs]);y=np.stack([r['p1'] for r in rs]);xm=x[fi].mean(0);xs=np.maximum(x[fi].std(0),.05)
    P=rng.choice((-1.,1.),size=(512,x.shape[1]))/np.sqrt(x.shape[1]);C=rng.choice((-1.,1.),size=(512,64))/8
    cx=np.stack([unit(P@((v-xm)/xs)) for v in x]);cy=np.stack([unit(P@((v-xm)/xs)) for v in y])
    f0=np.stack([physical(r,0) for r in rs]);f1=np.stack([physical(r,1) for r in rs]);fm=f0[fi].mean(0);fs=np.maximum(f0[fi].std(0),.05);R=rng.choice((-1.,1.),size=(256,f0.shape[1]))/np.sqrt(f0.shape[1])
    fields=(f0-fm)/fs@R.T;teachers=(f1-fm)/fs@R.T;eff=np.stack([effect(r) for r in rs])
    ep=_pin(('KIT-context-native-encoder',seed,tuple(map(float,xm)),tuple(map(float,xs)),tuple(map(float,fm)),tuple(map(float,fs))))
    def native_cue(q):return core.compute_stimulus_vec64(core.encode_text(q)).detach().float().cpu().numpy().reshape(-1).copy()
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    forms=collections.defaultdict(list)
    for i in he:
        for q in caps[i]:forms[q].append(i)
    pairs=[]
    for q,ids in sorted(forms.items()):
        h=unit(C@unit(cache[q]['native64']))
        for k,i in enumerate(ids):
            for j in ids[:k]:
                if rs[i]['group']==rs[j]['group'] or not np.any(abs(eff[i]-eff[j])>=np.array([.35,.35,np.pi/4])):continue
                true=[observe(rs[v]['id'],rs[v]['pin'],h,[cx[v]],fields[v],width=512) for v in (i,j)]
                wrong=observe(rs[i]['id'],_pin(('simulated-misassociation',rs[i]['pin'],rs[j]['pin'])),h,[cx[i]],fields[j],width=512)
                ob=[wrong,true[1]]
                m=ContextEffectMemory(ob,ep,width=512,mode='concat',support=.8,margin=.05);p=m.pin()
                r=[m.query(h,cy[v],expected=p,expected_encoder=ep) for v in (i,j)]
                if any(z is None or z.source_hash!=o.digest() or np.linalg.norm(z.vector)<1e-12 for z,o in zip(r,ob)):continue
                stage=ContextEffectMemory(ob,ep,width=512,mode='concat',support=.8,margin=.05)
                correction=revise(stage,wrong.source,wrong.source_pin,true[0],expected=stage.pin(),observed=tuple((z,h,cy[v]) for v,z in zip((i,j),r)))
                if not correction['corrected']:continue
                fresh=[stage.query(h,cy[v],expected=stage.pin(),expected_encoder=ep) for v in (i,j)]
                if any(z is None or np.linalg.norm(z.vector)<1e-12 for z in fresh):continue
                pairs.append(dict(q=q,h=h,memory=m,ob=ob,replacement=true[0],corrected_pin=stage.pin(),rows=[dict(i=v,cue=native_cue(q),context=cy[v],receipt=z,field=np.asarray(z.vector),corrected=zz,corrected_field=np.asarray(zz.vector)) for v,z,zz in zip((i,j),r,fresh)]))
    if not pairs:return dict(seed=seed,qualified=False,eligible_pairs=0)
    # Choose pairs by source and exact qualification, before physical audit.
    selected=pairs[:2];held=[]
    for pair in selected:
        for r in pair['rows']:
            r['teacher']=teachers[r['i']];held.append(r)
    train=[]
    for i in rng.permutation(fi):
        if caps[i] and np.linalg.norm(fields[i])>1e-12 and np.linalg.norm(teachers[i])>1e-12:
            train.append(dict(cue=native_cue(caps[i][0]),field=fields[i],teacher=teachers[i]))
        if len(train)>=36:break
    if len(train)<12:return dict(seed=seed,qualified=False,eligible_pairs=len(pairs),train=len(train))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    warm_spikes=0.
    for q in ('standing','sitting','walking','move forward','turn slowly','stay still','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm_spikes+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in train],.90))
    def gain(x):return max(1e-8,2.*min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def aff64(r,z):return np.concatenate((r['cue'],gain(z)*unit(z)*np.linalg.norm(r['cue'])))
    def aff(r,z):return torch.from_numpy(aff64(r,z).astype(np.float32))[None,:]
    rand=np.random.default_rng(seed+212000);perm=rand.permutation(256);sign=rand.choice((-1,1),size=256)
    def rotate(z):return np.asarray(z)[perm]*sign
    def mispair(z,j):
        other=train[(j+7)%len(train)]['field'];return unit(other)*np.linalg.norm(z)
    actual=np.stack([aff64(r,r['field']) for r in train+held]+[aff64(r,r['corrected_field']) for r in held]);rot=np.stack([aff64(r,rotate(r['field'])) for r in train+held]+[aff64(r,rotate(r['corrected_field'])) for r in held]);gd=float(np.max(abs(actual@actual.T-rot@rot.T)));assert gd<=1e-10*max(1.,float(np.max(abs(actual@actual.T))))
    states={m:[] for m in ('actual','rotated','mispaired')};teacher_states=[];local=physical_ticks=0;training={m:0 for m in states}
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+212031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+212131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(r,r['teacher'])) for r in train];local+=len(t)
        for mode in states:
            tree=deepcopy(init)
            for _ in range(12):
                for j,(r,yv) in enumerate(zip(train,t)):
                    zz=r['field'] if mode=='actual' else rotate(r['field']) if mode=='rotated' else mispair(r['field'],j)
                    train_branch(tree,aff(r,zz),yv,eta=.02);training[mode]+=1;local+=1
            assert torch.equal(tree.w_syn[:,:64],init.w_syn[:,:64]);states[mode].append((tree.mask[64:].clone(),tree.w_syn[:,64:].clone()))
        teacher_states.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
    assert len(set(training.values()))==1
    def install(field,pretrained):
        for i,c in enumerate(columns):c.dendrite=WidenedDendrite(stock[i],torch.as_tensor(field,dtype=stock[i].w_syn.dtype),seed=seed+212031+i,gain=gain(field),pretrained=pretrained[i])
    def theta():return [(pin(c.dendrite.w_syn),pin(c.dendrite.mask),pin(c.dendrite.alpha)) for c in columns]
    def collect(r,n,lease=None,memory=None,h=None):
        nonlocal physical_ticks
        fixed=theta();s=[];m=[];v=[];x=torch.as_tensor(r['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(n):
            if lease is not None:assert lease.enforce(memory,h,r['context'],expected=memory.pin(),expected_encoder=ep,expected_receipt=lease.receipt.digest())
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta()==fixed;physical_ticks+=n;return tuple(np.stack(t) for t in (s,m,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def lease_start(pair,r):
        m=pair['memory'];return begin(columns,m,r['receipt'],pair['h'],r['context'],seed=seed+212031,gain=gain(r['field']),pretrained=states['actual'],expected=m.pin(),expected_encoder=ep,expected_receipt=r['receipt'].digest())
    def metric(z,t):return dict(branch_mse=float(np.mean((z[2]-t[2])**2)),mesh_mse=float(np.mean((z[1]-t[1])**2)),spike_hamming=float(np.mean(z[0]!=t[0])))
    def direct(field):
        fixed=theta()
        for c in columns:
            d=c.dendrite;z=torch.as_tensor(field,dtype=d.w_syn.dtype,device=d.w_syn.device);d.rich=(z/torch.linalg.vector_norm(z)).detach().clone();d.gain=gain(field)
        assert theta()==fixed
    cases=[]
    try:
        for pair in selected:
            r,other=pair['rows'];m=pair['memory'];f0=r['field'];f1=r['corrected_field']
            restore();lease=lease_start(pair,r);assert lease is not None
            prefix=collect(r,16,lease,m,pair['h']);imgs=[physical_image(c.dendrite) for c in columns];fixed=theta()
            rev=revise(m,pair['ob'][0].source,pair['ob'][0].source_pin,pair['replacement'],expected=m.pin(),observed=tuple((z['receipt'],pair['h'],z['context']) for z in pair['rows']))
            assert rev['corrected'] and m.pin()==pair['corrected_pin']
            fresh=m.query(pair['h'],r['context'],expected=m.pin(),expected_encoder=ep);assert fresh==r['corrected']
            assert m.resolve(r['receipt'],pair['h'],r['context'],expected=m.pin(),expected_encoder=ep,expected_receipt=r['receipt'].digest()) is None
            assert rebind(lease,m,fresh,pair['h'],r['context'],gain=gain(f1),expected=m.pin(),expected_encoder=ep,expected_receipt=fresh.digest())
            assert theta()==fixed and all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(imgs,columns))
            live=collect(r,32,lease,m,pair['h'])
            restore();install(f0,states['actual']);p=collect(r,16);direct(f1);reference=collect(r,32);assert same(prefix,p) and same(live,reference)
            restore();install(f0,states['actual']);p=collect(r,16);stale=collect(r,32);assert same(prefix,p)
            restore();install(f0,states['actual']);p=collect(r,16);direct(r['teacher']);truth=collect(r,32);assert same(prefix,p)
            restore();install(rotate(f0),states['rotated']);rp=collect(r,16);direct(rotate(f1));rot=collect(r,32)
            restore();install(rotate(f0),states['rotated']);p=collect(r,16);rot_stale=collect(r,32);assert same(rp,p)
            restore();install(rotate(f0),states['rotated']);p=collect(r,16);direct(rotate(r['teacher']));rot_truth=collect(r,32);assert same(rp,p)
            # Other same-caption actual context: source receipt new generation,
            # existing field and physical response must remain unaffected.
            new_other=m.query(pair['h'],other['context'],expected=m.pin(),expected_encoder=ep);assert new_other is not None
            restore();install(other['field'],states['actual']);prior=collect(other,16)
            restore();z=dict(other,receipt=new_other,field=np.asarray(new_other.vector));lease=lease_start(pair,z);assert lease is not None;current=collect(z,16,lease,m,pair['h'])
            cases.append(dict(reference_exact=True,physical_continuity=True,theta_exact=True,old_receipt_refused=True,protected_other_native_exact=same(prior,current),protected_other_field_error=float(np.max(abs(other['field']-z['field']))),spike_difference=not np.array_equal(live[0],stale[0]),first_spike_difference=next((i+1 for i,(l,s) in enumerate(zip(live[0],stale[0])) if not np.array_equal(l,s)),None),actual=dict(corrected=metric(live,truth),stale=metric(stale,truth)),rotated=dict(corrected=metric(rot,rot_truth),stale=metric(rot_stale,rot_truth))))
        return dict(seed=seed,qualified=True,eligible_pairs=len(pairs),evaluated_pairs=len(selected),cases=cases,gram_delta=gd,train_updates=training,physical_ticks=physical_ticks,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);r2=[]
    for r in rs:
        z,w=pre(r,0),pre(r,1)
        if z is not None and w is not None:r2.append(dict(r,p0=z,p1=w))
    native=Native(a.assets,186101);cache=encode(native,r2,186101);out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else [];seeds=(209101,209111,209121)
    for seed in seeds:
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,r2,cache);out.append(z);print(z,flush=True)
        finally:core.close()
        result=dict(scope='live explicit correction of simulated misassociated actual same-caption context, fixed Theta/cue/physiology, current context receipt; matched Gram and actual measured teacher; protected other context; no speech claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=out,complete=len(out)==len(seeds));t=a.out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');t.replace(a.out)
