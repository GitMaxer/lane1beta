"""M157 long-horizon causal continuation against stale textual M in live native Flat.
Previously unobserved authored synonym phrases, independent observed paired
physical frames. No activity ID passed to query. Frozen trained afferents,
equal-norm sham, independent physical reconstruction and real text-source
swap at tick boundary. No free-language claims.
"""
import argparse,json,random
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from .benchmark_compositional_context_authority import prepare_corpus,physical,policy,audit
from .benchmark_wisdm_physical_views import read_cache
from .benchmark_scope_operator import ASSETS
from .wisdm_sensor_geometry import WISDM_SHA
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
from .compositional_context_authority import begin_compositional
from .local_dendritic_intervention import unit,pin
from .live_field_lease import physical_image,equal_image
from .widened_dendrite import WidenedDendrite
from .benchmark_learned_flat import expanded
from .branch_local_credit import train_branch,measured_voltage
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,bank,comp,old,new,cues,native64,cache,users,prospective):
    au,da,cal,held,obs,support=physical(seed,cache,users,comp,cues,native64);pol=policy(au,cues);before,ood,live=audit(au,da,held,cues,pol)
    bank2,comp2,_,_,cues2,native642=prospective;au2,da2,_,held2,_,_=physical(seed,cache,users,comp2,cues2,native642)
    after,ood2,live2=audit(au2,da2,held2,cues2,pol)
    # Pair by held order, not semantic identity or physical outcome.
    index={id(row):i for i,row in enumerate(held)};index2={id(row):i for i,row in enumerate(held2)};new_ids={index2[id(row)] for row,q,r,f in live2};old_ids={index[id(row)] for row,q,r,f in live}
    # Match the same fixed held order in independent current M owners.
    oldmap={index[id(row)]:(row,q,r,f) for row,q,r,f in live}
    newmap={index2[id(row)]:(row,q,r,f) for row,q,r,f in live2}
    lost=sorted(i for i in old_ids-new_ids if held[i]['name']=='synonym')
    gained=sorted(i for i in new_ids-old_ids if held[i]['name']=='synonym')
    choices=(gained or lost) if seed!=128101 else (lost or gained)
    if not choices or len(support)<4:return dict(seed=seed,qualified=False,before=before,prospective_after=after,lost_synonyms=len(lost),gained_synonyms=len(gained))
    i=choices[0];row0=held[i];oldcase=oldmap.get(i);newcase=newmap.get(i);f0=None if oldcase is None else oldcase[3];expected_new=None if newcase is None else newcase[3]
    assert (f0 is None)!=(expected_new is None)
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
    def aff(row,z):return torch.from_numpy(np.concatenate((row['cue'],gain(z)*unit(z)*np.linalg.norm(row['cue']))).astype(np.float32))[None,:]
    states=[];teacher_states=[];local=0;physical_ticks=0
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+153031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+153131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(row,row['teacher'])) for row in support];local+=len(t)
        for _ in range(12):
            for row,y in zip(support,t):train_branch(init,aff(row,row['field']),y,eta=.02);local+=1
        states.append((init.mask[64:].clone(),init.w_syn[:,64:].clone()));teacher_states.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
    ticks=8;rng=np.random.default_rng(seed+153000);perm=rng.permutation(256);sign=rng.choice((-1,1),size=256)
    def collect(row,lease=None,count=8):
        nonlocal physical_ticks
        theta=[pin(c.dendrite.w_syn) for c in columns];s=[];m=[];v=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(count):
            if lease is not None:assert lease.enforce(row['word_cues'],row['x'],row['y'])
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[pin(c.dendrite.w_syn) for c in columns];physical_ticks+=count;return tuple(np.stack(t) for t in (s,m,v))
    def install(field,pretrained,images=None,gain_field=None):
        for i,c in enumerate(columns):
            d=stock[i] if images is None else deepcopy(stock[i])
            if images is not None:
                for k,v in images[i].items():setattr(d,k,deepcopy(v))
            c.dendrite=WidenedDendrite(d,torch.as_tensor(field,dtype=d.w_syn.dtype),seed=seed+153031+i,gain=gain(field if gain_field is None else gain_field),pretrained=pretrained[i])
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    try:
        # Current history and source-only change at live tick boundary.
        restore();lease=None
        if oldcase is not None:
            _,q0,r0,f0=oldcase;lease=begin_compositional(columns,au,q0,row0['word_cues'],r0,row0['x'],row0['y'],seed=seed+153031,gain=gain(f0),pretrained=states);assert lease is not None
        first=collect(row0,lease);image=[physical_image(c.dendrite) for c in columns]
        bank.replace(old.source,new,expected_pin=bank.pin(),expected_old=old.pin);assert bank.diagnostic_state()==bank2.diagnostic_state()
        if oldcase is not None:assert au.qualify(q0,row0['word_cues'],r0,row0['x'],row0['y'],expected_pin=q0.pin) is None
        au.refresh(expected_pin=au.pin());dp=da.pin();q=au.query(row0['word_cues'],expected_pin=au.pin(),**pol);r=da.admit(row0['x'],row0['y'],expected_pin=dp);f=au.qualify(q,row0['word_cues'],r,row0['x'],row0['y'],expected_pin=au.pin())
        assert (f is None)==(expected_new is None)
        if lease is not None:
            ok=lease.refresh(q,row0['word_cues'],r,row0['x'],row0['y'],gain=gain(f) if f is not None else 1.);assert not ok and f is None;lease=None
        else:
            assert f is not None and np.array_equal(f,expected_new)
            lease=begin_compositional(columns,au,q,row0['word_cues'],r,row0['x'],row0['y'],seed=seed+153031,gain=gain(f),pretrained=states);assert lease is not None
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(image,columns))
        actual=collect(row0,lease,count=64)
        # Counterfactual without the corpus update, same warm state, cue
        # and frozen resident weights. No stale receipt bypass in actual
        # path: reconstructed independent diagnostic branch only.
        restore()
        if f0 is not None:install(f0,states)
        stale_first=collect(row0);stale_second=collect(row0,count=64)
        # Independent reconstruction of the new route at identical
        # biological state, not from stale authority, validates lifecycle.
        restore()
        if f0 is not None:install(f0,states)
        ref_first=collect(row0);ref_images=[physical_image(c.dendrite) for c in columns]
        if f is not None:install(np.asarray(f),states,images=ref_images)
        else:
            for c,d,img in zip(columns,stock,ref_images):
                v=deepcopy(d)
                for k,z in img.items():setattr(v,k,deepcopy(z))
                c.dendrite=v
        ref_second=collect(row0,count=64)
        # Equal-norm shuffled rich field on a separately reconstructed
        # diagnostic continuation of the same pre-swap history. This does
        # not access the current authority or alter the actual trace.
        restore()
        if f0 is not None:install(f0,states)
        sham_prefix=collect(row0);sham_images=[physical_image(c.dendrite) for c in columns]
        rich=np.asarray(f if f is not None else f0)
        install(rich[perm]*sign,states,images=sham_images,gain_field=rich)
        sham=collect(row0,count=64)
        assert same(first,sham_prefix)
        metrics={}
        for h in (4,8,16,32,64):
            aa=tuple(x[:h] for x in actual);bb=tuple(x[:h] for x in stale_second);cc=tuple(x[:h] for x in sham)
            metrics[str(h)]=dict(spike_hamming=float(np.mean(aa[0]!=bb[0])),mesh_rms=float(np.sqrt(np.mean((aa[1]-bb[1])**2))),branch_rms=float(np.sqrt(np.mean((aa[2]-bb[2])**2))),sham_spike_hamming=float(np.mean(cc[0]!=bb[0])),sham_mesh_rms=float(np.sqrt(np.mean((cc[1]-bb[1])**2))),sham_branch_rms=float(np.sqrt(np.mean((cc[2]-bb[2])**2))))
        diff=np.flatnonzero(np.any(actual[0]!=stale_second[0],axis=1));first_spike=int(diff[0]+1) if len(diff) else None
        return dict(seed=seed,qualified=True,direction='gained' if f0 is None else 'lost',horizons=metrics,first_changed_spike_tick=first_spike,lost_synonyms=len(lost),gained_synonyms=len(gained),old_joint=len(old_ids),new_joint=len(new_ids),before_prefix_exact=same(first,stale_first) and same(first,ref_first),post_reference_exact=same(actual,ref_second),spike_difference=not np.array_equal(actual[0],stale_second[0]),spike_hamming=float(np.mean(actual[0]!=stale_second[0])),mesh_difference=not np.array_equal(actual[1],stale_second[1]),mesh_rms=float(np.sqrt(np.mean((actual[1]-stale_second[1])**2))),branch_rms=float(np.sqrt(np.mean((actual[2]-stale_second[2])**2))),continuity=True,independent_corpus_exact=True,warm_ticks=64,warm_spikes=warm_spikes,physical_ticks=physical_ticks,local_branch_ticks=local,rollback_exact=True)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (128101,128111,128121,157101):
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);bank,comp,old,new,cues,native64=prepare_corpus(a.assets,seed);prospective=prepare_corpus(a.assets,seed,swap=True)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,bank,comp,old,new,cues,native64,cache,users,prospective);out.append(z);print(z,flush=True)
        finally:core.close()
        result=dict(scope='64-tick post-swap causal recurrence, source-only route change vs stale and equal-norm diagnostic sham, frozen native learned afferents',sources=[WIKI_URL,'https://doi.org/10.24432/C5HK59'],wiki_sha=WIKI_SHA,wisdm_sha=WISDM_SHA,assets=ASSETS,panels=out,complete=len(out)==4);tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
