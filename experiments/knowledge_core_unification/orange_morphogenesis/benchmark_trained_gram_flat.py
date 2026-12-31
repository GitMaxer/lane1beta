"""M164 fair learned rich-field control: actual vs trained Gram-isometric
rotation vs source-mispaired association, same initial mask/weights,
same independent observed TRAIN and teacher, same update budget.
Real native warm Flat; unseen authored synonym physical witness, no
decoder/readout manipulation. Physical utility, not free speech.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from copy import deepcopy
from .benchmark_compositional_context_authority import prepare_corpus,physical,policy,audit
from .benchmark_wisdm_physical_views import read_cache
from .benchmark_scope_operator import ASSETS
from .wisdm_sensor_geometry import WISDM_SHA
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
from .compositional_context_authority import begin_compositional
from .local_dendritic_intervention import unit,pin
from .widened_dendrite import WidenedDendrite
from .benchmark_learned_flat import expanded
from .branch_local_credit import train_branch,measured_voltage
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,bank,comp,cues,native64,cache,users):
    au,da,cal,held,obs,support=physical(seed,cache,users,comp,cues,native64);pol=policy(au,cues);out,ood,live=audit(au,da,held,cues,pol)
    syn=[x for x in live if x[0]['name']=='synonym'];seen=[x for x in live if x[0]['name']=='seen'];selected=syn[:4]+seen[:4]
    if not syn or len(support)<4:return dict(seed=seed,qualified=False,physical_candidates=out)
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    warm_spikes=0.
    for phrase in ("walking forward","standing still","typing on a keyboard","eating soup","drinking from a cup","folding clothes","clapping hands","kicking a ball"):
        x=core.compute_stimulus_vec64(core.encode_text(phrase))
        for _ in range(8):warm_spikes+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in support],.90))
    def gain(x):return max(1e-8,2.*min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def aff64(row,z):return np.concatenate((row['cue'],gain(z)*unit(z)*np.linalg.norm(row['cue'])))
    def aff(row,z):return torch.from_numpy(aff64(row,z).astype(np.float32))[None,:]
    rand=np.random.default_rng(seed+164000);perm=rand.permutation(256);sign=rand.choice((-1,1),size=256)
    def rotate(z):return np.asarray(z)[perm]*sign
    fields=[np.asarray(z['field']) for z in support]
    # Choose wrong field on TRAIN only, independent of teacher output.
    # Preserve power; unlike rotation this intentionally breaks source
    # association. It is not a permitted physical source route.
    def mispair(z,i):
        opts=[fields[(i+j)%len(fields)] for j in range(len(fields)) if not np.array_equal(fields[(i+j)%len(fields)],z)]
        if not opts:return rotate(z)
        v=opts[0];return unit(v)*np.linalg.norm(z)
    actual=np.stack([aff64(r,r['field']) for r in support]+[aff64(r,f) for r,q,rr0,f in selected]);sham=np.stack([aff64(r,rotate(r['field'])) for r in support]+[aff64(r,rotate(f)) for r,q,rr0,f in selected])
    gd=float(np.max(abs(actual@actual.T-sham@sham.T)));gdf=float(np.max(abs(actual.astype(np.float32).astype(float)@actual.astype(np.float32).astype(float).T-sham.astype(np.float32).astype(float)@sham.astype(np.float32).astype(float).T)));gscale=max(1.,float(np.max(abs(actual@actual.T))))
    assert gd<=1e-10*gscale and gdf<=1e-6*gscale
    modes=('actual','rotated','mispaired');states={m:[] for m in modes};teacher_states=[];local=physical_ticks=0;local_errors={m:[] for m in modes};training={m:0 for m in modes}
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+164031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+164131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(row,row['teacher'])) for row in support];local+=len(t)
        for mode in modes:
            tree=deepcopy(init)
            for _ in range(12):
                for j,(row,y) in enumerate(zip(support,t)):
                    z=row['field'] if mode=='actual' else rotate(row['field']) if mode=='rotated' else mispair(row['field'],j)
                    train_branch(tree,aff(row,z),y,eta=.02);training[mode]+=1;local+=1
            assert torch.equal(tree.w_syn[:,:64],init.w_syn[:,:64]);states[mode].append((tree.mask[64:].clone(),tree.w_syn[:,64:].clone()))
            errs=[]
            for j,(row,q,r,f) in enumerate(selected):
                z=f if mode=='actual' else rotate(f) if mode=='rotated' else mispair(f,j)
                y=measured_voltage(teacher,aff(row,row['teacher']));x=measured_voltage(tree,aff(row,z));errs.append(float((x-y).square().mean()));local+=2
            local_errors[mode].append(errs)
        teacher_states.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
    assert len(set(training.values()))==1
    ticks=8
    def collect(row,lease=None):
        nonlocal physical_ticks
        theta=[pin(c.dendrite.w_syn) for c in columns];s=[];m=[];v=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            if lease is not None:assert lease.enforce(row['word_cues'],row['x'],row['y'])
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[pin(c.dendrite.w_syn) for c in columns];physical_ticks+=ticks;return tuple(np.stack(t) for t in (s,m,v))
    def install(field,pretrained):
        for i,c in enumerate(columns):c.dendrite=WidenedDendrite(stock[i],torch.as_tensor(field,dtype=stock[i].w_syn.dtype),seed=seed+164031+i,gain=gain(field),pretrained=pretrained[i])
    cases=[]
    try:
        for j,(row,q,r,f) in enumerate(selected):
            restore();lease=begin_compositional(columns,au,q,row['word_cues'],r,row['x'],row['y'],seed=seed+164031,gain=gain(f),pretrained=states['actual']);assert lease is not None;real=collect(row,lease)
            restore();install(f,states['actual']);reference=collect(row);assert all(np.array_equal(x,y) for x,y in zip(real,reference))
            restore();install(rotate(f),states['rotated']);rot=collect(row)
            restore();install(mispair(f,j),states['mispaired']);wrong=collect(row)
            restore();stocktrace=collect(row)
            restore();install(row['teacher'],teacher_states);truth=collect(row)
            def metric(z):return dict(branch_mse=float(np.mean((z[2]-truth[2])**2)),mesh_mse=float(np.mean((z[1]-truth[1])**2)),spike_hamming=float(np.mean(z[0]!=truth[0])))
            cases.append(dict(form=row['name'],exact_reference=True,metrics=dict(actual=metric(real),rotated=metric(rot),mispaired=metric(wrong),stock=metric(stocktrace)),spike_changed=not np.array_equal(real[0],stocktrace[0]),local_voltage={m:float(np.mean(np.asarray(local_errors[m])[:,j])) for m in modes}))
        return dict(seed=seed,qualified=True,eligible_synonyms=len(syn),eligible_seen=len(seen),cases=cases,gram_delta=gd,native_gram_delta=gdf,train_updates=training,physical_ticks=physical_ticks,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,rollback_exact=True)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (164101,164111,164121):
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);bank,comp,_,_,cues,native64=prepare_corpus(a.assets,seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,bank,comp,cues,native64,cache,users);out.append(z);print(z,flush=True)
        finally:core.close()
        result=dict(scope='equal training budget actual rich field versus whole-Gram rotated geometry and source-mispaired association, fresh warm Flat',sources=[WIKI_URL,'https://doi.org/10.24432/C5HK59'],wiki_sha=WIKI_SHA,wisdm_sha=WISDM_SHA,assets=ASSETS,panels=out,complete=len(out)==3);tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
