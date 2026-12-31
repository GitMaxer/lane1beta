"""M185 explicit source correction while full Flat is active. No weight
retraining, direct Mesh update, decoder or held outcome selection. The
teacher is a measured physical effect fed through the SAME frozen dendrite
from the same causally accumulated prefix; it is diagnostic only.
"""
import argparse,json,random
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from .benchmark_demonstration_lifecycle import prepare
from .benchmark_active_lexical_morphogenesis import NEW
from .benchmark_active_cue_revision import run as context
from .benchmark_hapt_effects import load,HAPT_SHA,vector
from .benchmark_hapt_directed_roles import STATES
from .benchmark_corpus_directed_prediction import GOALS
from .active_cue_native_lease import begin
from .active_cue_native_revision import rebind
from .live_field_lease import physical_image,equal_image
from .local_dendritic_intervention import unit,pin
from .widened_dendrite import WidenedDendrite
from .benchmark_learned_flat import expanded
from .branch_local_credit import train_branch,measured_voltage
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,events,users,ids,rep,grammar,lexical):
    ctx=context(seed,events,users,ids,rep,grammar,lexical,return_context=True)
    if not ctx['contexts']:return dict(seed=seed,qualified=False,eligible=0)
    train=ctx['train'];forms={v:k for k,v in ids.items()}
    def cue(req):return core.compute_stimulus_vec64(core.encode_text(forms[req])).detach().float().cpu().numpy().reshape(-1).copy()
    for r,a in zip(train,[a for _ in range(6) for a in STATES]):r['cue']=cue(ids[GOALS[STATES[a][1]][0]])
    selected=[(c,r) for c in ctx['contexts'] for r in c['cases'][:2]]
    # Select order before teacher measurement; no spike/output ranking.
    for c,r in selected:
        r['cue']=cue(r['request']);r['teacher']=np.asarray(vector(r['event']['after'],r['event']['before'],256,'boundary_state'))-r['x']
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    warm_spikes=0.
    for q in ('standing','sitting','lying','move from standing to sitting','stay seated','stand upright','remain standing','lie on the floor'):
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
    rand=np.random.default_rng(seed+185000);perm=rand.permutation(256);sign=rand.choice((-1,1),size=256)
    def rotate(z):return np.asarray(z)[perm]*sign
    actual=np.stack([aff64(r,r['field']) for r in train]+[aff64(r,z) for c,r in selected for z in (r['old'].field,r['new'].field,r['teacher'])])
    rotated=np.stack([aff64(r,rotate(r['field'])) for r in train]+[aff64(r,rotate(z)) for c,r in selected for z in (r['old'].field,r['new'].field,r['teacher'])])
    gram=float(np.max(abs(actual@actual.T-rotated@rotated.T)));assert gram<=1e-10*max(1.,float(np.max(abs(actual@actual.T))))
    states={m:[] for m in ('actual','rotated')};local=physical_ticks=0;training={m:0 for m in states}
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+185031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+185131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(r,r['teacher'])) for r in train];local+=len(t)
        for mode in states:
            tree=deepcopy(init)
            for _ in range(12):
                for r,y in zip(train,t):
                    z=r['field'] if mode=='actual' else rotate(r['field'])
                    train_branch(tree,aff(r,z),y,eta=.02);training[mode]+=1;local+=1
            assert torch.equal(tree.w_syn[:,:64],init.w_syn[:,:64]);states[mode].append((tree.mask[64:].clone(),tree.w_syn[:,64:].clone()))
    assert len(set(training.values()))==1
    def theta():return [(pin(c.dendrite.w_syn),pin(c.dendrite.mask),pin(c.dendrite.alpha)) for c in columns]
    def install(field,pretrained):
        for i,c in enumerate(columns):c.dendrite=WidenedDendrite(stock[i],torch.as_tensor(field,dtype=stock[i].w_syn.dtype),seed=seed+185031+i,gain=gain(field),pretrained=pretrained[i])
    def direct_field(field):
        old=theta()
        for c in columns:
            d=c.dendrite;z=torch.as_tensor(field,dtype=d.w_syn.dtype,device=d.w_syn.device);d.rich=(z/torch.linalg.vector_norm(z)).detach().clone();d.gain=gain(field)
        assert theta()==old
    def collect(r,n,lease=None,memory=None,ep=None):
        nonlocal physical_ticks
        fixed=theta();s=[];m=[];v=[];x=torch.as_tensor(r['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(n):
            if lease is not None:assert lease.enforce(memory,r['request'],r['cg'],expected=memory.pin(),expected_encoder=ep,expected_receipt=lease.receipt.digest())
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta()==fixed;physical_ticks+=n;return tuple(np.stack(t) for t in (s,m,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def metric(z,truth):return dict(branch_mse=float(np.mean((z[2]-truth[2])**2)),mesh_mse=float(np.mean((z[1]-truth[1])**2)),spike_hamming=float(np.mean(z[0]!=truth[0])))
    cases=[];protected=0
    try:
        for c,r in selected:
            old,new,ep=c['before'],c['after'],c['encoder_pin'];rev=c['revision'];f0=r['old'].field;f1=r['new'].field
            restore();lease=begin(columns,old,r['old'],r['request'],r['cg'],seed=seed+185031,gain=gain(f0),pretrained=states['actual'],expected=old.pin(),expected_encoder=ep,expected_receipt=r['old'].digest());assert lease is not None
            prefix=collect(r,16,lease,old,ep);dyn=[physical_image(z.dendrite) for z in columns];fixed=theta()
            assert new.resolve(r['old'],r['request'],r['cg'],expected=new.pin(),expected_encoder=ep,expected_receipt=r['old'].digest()) is None
            assert rebind(lease,new,rev,r['new'],r['request'],r['cg'],gain=gain(f1),expected=new.pin(),expected_encoder=ep,expected_receipt=r['new'].digest())
            assert theta()==fixed and all(equal_image(a,physical_image(z.dendrite)) for a,z in zip(dyn,columns))
            live=collect(r,32,lease,new,ep)
            restore();install(f0,states['actual']);ref_prefix=collect(r,16);direct_field(f1);ref=collect(r,32);assert same(prefix,ref_prefix) and same(live,ref)
            restore();install(f0,states['actual']);stale_prefix=collect(r,16);stale=collect(r,32);assert same(stale_prefix,prefix)
            restore();install(f0,states['actual']);teacher_prefix=collect(r,16);direct_field(r['teacher']);truth=collect(r,32);assert same(prefix,teacher_prefix)
            restore();install(rotate(f0),states['rotated']);rot_prefix=collect(r,16);direct_field(rotate(f1));rot_new=collect(r,32)
            restore();install(rotate(f0),states['rotated']);rot_stale_prefix=collect(r,16);rot_stale=collect(r,32);assert same(rot_prefix,rot_stale_prefix)
            restore();install(rotate(f0),states['rotated']);rp=collect(r,16);direct_field(rotate(r['teacher']));rot_truth=collect(r,32);assert same(rot_prefix,rp)
            cases.append(dict(reference_exact=True,physical_continuity=True,theta_exact=True,stale_rejected=True,spike_difference=not np.array_equal(live[0],stale[0]),first_spike_difference=next((i+1 for i,(l,s) in enumerate(zip(live[0],stale[0])) if not np.array_equal(l,s)),None),actual=dict(corrected=metric(live,truth),stale=metric(stale,truth)),rotated=dict(corrected=metric(rot_new,rot_truth),stale=metric(rot_stale,rot_truth))))
        for c in ctx['contexts']:
            if not c['protected_cases']:continue
            r=c['protected_cases'][0];r['cue']=cue(r['request']);ep=c['encoder_pin'];traces=[]
            for mode in ('before','after'):
                memory=c[mode];receipt=r['old' if mode=='before' else 'new']
                restore();lease=begin(columns,memory,receipt,r['request'],r['cg'],seed=seed+185031,gain=gain(receipt.field),pretrained=states['actual'],expected=memory.pin(),expected_encoder=ep,expected_receipt=receipt.digest());assert lease is not None
                traces.append(collect(r,16,lease,memory,ep))
            assert same(*traces);protected+=1
        return dict(seed=seed,qualified=True,eligible=len(selected),cases=cases,protected_native_exact=protected,gram_delta=gram,train_updates=training,physical_ticks=physical_ticks,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');ids,rep,grammar,lexical,info=prepare(a.assets,extra=tuple(q for v in NEW.values() for q in v))
    out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    # All source-qualified M183 panels; selection pre-registered by source
    # feasibility, not held outcome improvement or physical response.
    seeds=(171131,180131,180141)
    for seed in seeds:
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,events,users,ids,rep,grammar,lexical);out.append(z);print(z,flush=True)
        finally:core.close()
        result=dict(scope='live explicit source correction with cue/Theta fixed; matched full Gram trained sham; teacher is true held physical effect through same frozen weights after identical prefix; no speech claim',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,panels=out,complete=len(out)==len(seeds));tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
