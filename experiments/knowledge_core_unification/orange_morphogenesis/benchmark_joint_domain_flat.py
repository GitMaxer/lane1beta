"""M135 actual warm Flat joint cue+physical-domain native afferent lease.
Discovered WISDM physical domains and source-observed authored cue
cooccurrence. Ambiguous cue set alone cannot activate a field; independently
measured current physical pair qualifies exactly one. Real synapses and
native ticks, reference reconstruction, current generation refresh/withdraw.
"""
import argparse,json,random
from pathlib import Path
from copy import deepcopy
from hashlib import sha256
import numpy as np
import torch
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest
from .physical_domain_inventory import build_geometry,empty,add,revoke
from .prepared_physical_domains import DomainAuthority
from .cue_domain_ledger import empty as empty_ledger,attach,refresh
from .prepared_cue_domain_ledger import CueAuthority
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD
from .local_dendritic_intervention import unit,pin
from .joint_domain_field_lease import begin_joint,qualify
from .live_field_lease import physical_image,equal_image
from .widened_dendrite import WidenedDendrite
from .benchmark_learned_flat import expanded
from .branch_local_credit import train_branch,measured_voltage
from ziwago.organism.trainer_handoff import data_sha256

def prepare(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:26],'support':u[26:34],'held':u[34:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return x,y,[sha256(f'{WISDM_SHA}:{p}:{a}:paired-window'.encode()).hexdigest() for p,a in rows],[str(p) for p,a in rows],[a for p,a in rows]
    x,y,fs,fg,_=pack('fit');a,b,cs,cg,_=pack('cal');s,t,ss,sg,sc=pack('support');h,j,hs,hg,hc=pack('held')
    model=fit_embedding(x,y,fg,'pair',seed=seed);_,d,k,c,_,_=choose_clusters(model,x,y,a,b,cg,seed)
    geom=build_geometry(WISDM_SHA,fs,fg,model,d,c,zip(cs,cg,a,b));gp=geom.digest();o=empty(geom,gp);admitted=[]
    for source,participant,x0,y0,code in zip(ss,sg,s,t,sc):
        out=add(geom,o,source,participant,x0,y0,expected_geometry=gp,expected_owner=o.digest())
        if out is not None:o=out;admitted.append((source,code,x0,y0))
    op=o.digest();kw=dict(expected_geometry=gp,expected_owner=op)
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD));features={p:np.asarray(feature(n.views(tuple(n.ids(p))),'position_map')) for p in phrases}
    l=empty_ledger(geom,o,**kw);support=[]
    for i,(source,code,x0,y0) in enumerate(admitted):
        p=FORMS[code][i%3];l=attach(geom,o,l,source,features[p],**kw,expected_ledger=l.digest());v=next(z for z in o.observations if z.source==source);f=o.field(v.domain)
        if f is not None:support.append(dict(cue=features[p],field=np.asarray(f),teacher=(x0+y0)*.5))
    ca=CueAuthority(geom,o,l,expected_ledger=l.digest(),**kw);cp=ca.pin();da=DomainAuthority(geom,o,**kw);dp=da.pin()
    full=dict(min_support=-1.,temp=.05,max_candidates=3);bad=[ca.query(features[p],expected_pin=cp,**full) for p in CAL_BAD];tops=[z.support for z in bad if z is not None];gate=min(1.,float(np.nextafter(max(tops),np.inf))) if tops else 1.;policy=dict(min_support=gate,temp=.05,max_candidates=3)
    held=[]
    for code,x0,y0 in zip(hc,h,j):
        cue=features[FORMS[code][0]];r=da.admit(x0,y0,expected_pin=dp);q=ca.query(cue,expected_pin=cp,**policy)
        field=qualify(da,ca,r,q,x0,y0,cue,domain_pin=dp,cue_pin=cp)
        if field is None:continue
        obs=[z for z in o.observations if z.domain==r.domain]
        if len(set(z.participant for z in obs))<3:continue
        held.append(dict(cue=cue,x=x0,y=y0,field=np.asarray(field),teacher=(x0+y0)*.5,receipt=r,candidate=q,source=obs[0].source))
    return geom,o,l,support,held,policy

def run(core,seed,geom,owner,ledger,support,held,policy):
    if not held or len(support)<4:return dict(seed=seed,qualified=False,held=len(held),support=len(support))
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
    states=[];teacher_states=[];local=0
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+135031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+135131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(row,row['teacher'])) for row in support];local+=len(t)
        for _ in range(12):
            for row,y in zip(support,t):train_branch(init,aff(row,row['field']),y,eta=.02);local+=1
        states.append((init.mask[64:].clone(),init.w_syn[:,64:].clone()));teacher_states.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
    gp=geom.digest();op=owner.digest();lp=ledger.digest();kw=dict(expected_geometry=gp,expected_owner=op);ck=dict(**kw,expected_ledger=lp);ticks=8;physical=0
    def collect(row,lease=None):
        nonlocal physical
        s=[];m=[];v=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            if lease is not None:assert lease.enforce(row['x'],row['y'],row['cue'])
            q=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(q.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(q.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        physical+=ticks;return tuple(np.stack(z) for z in (s,m,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    results=[]
    try:
        # First four joint-qualified observations, no held physical result selection.
        for row in held[:4]:
            restore();d=DomainAuthority(geom,owner,**kw);c=CueAuthority(geom,owner,ledger,**ck)
            r=d.admit(row['x'],row['y'],expected_pin=d.pin());q=c.query(row['cue'],expected_pin=c.pin(),**policy)
            assert r==row['receipt'] and q==row['candidate']
            lease=begin_joint(columns,d,c,r,q,row['x'],row['y'],row['cue'],seed=seed+135031,gain=gain(row['field']),pretrained=states);assert lease is not None
            first=collect(row,lease);image=[physical_image(z.dendrite) for z in columns];theta=[pin(z.dendrite.w_syn) for z in columns]
            d.revoke(row['source'],expected_pin=d.pin());c.revoke(row['source'],expected_pin=c.pin());rr0=d.admit(row['x'],row['y'],expected_pin=d.pin());qq=c.query(row['cue'],expected_pin=c.pin(),**policy)
            f=qualify(d,c,rr0,qq,row['x'],row['y'],row['cue'],domain_pin=d.pin(),cue_pin=c.pin())
            if f is not None and rr0.domain==r.domain:
                assert lease.refresh(rr0,qq,row['x'],row['y'],row['cue'],gain=gain(f))
                assert all(equal_image(a,physical_image(z.dendrite)) for a,z in zip(image,columns)) and theta==[pin(z.dendrite.w_syn) for z in columns]
                second=collect(row,lease);ref_field=f;refreshed=True
            else:
                assert not lease.enforce(row['x'],row['y'],row['cue'])
                assert all(z.dendrite is s for z,s in zip(columns,stock)) and all(equal_image(a,physical_image(z.dendrite)) for a,z in zip(image,columns))
                second=collect(row);ref_field=None;refreshed=False
            # Independent reconstruction, no authority or lease involved;
            # same retrieved field and physical initial state.
            restore()
            for i,z in enumerate(columns):z.dendrite=WidenedDendrite(z.dendrite,torch.as_tensor(row['field'],dtype=z.dendrite.w_syn.dtype),seed=seed+135031+i,gain=gain(row['field']),pretrained=states[i])
            ref_first=collect(row);ref_images=[physical_image(z.dendrite) for z in columns]
            for i,(z,old,img) in enumerate(zip(columns,stock,ref_images)):
                ref=deepcopy(old)
                for k,v in img.items():setattr(ref,k,deepcopy(v))
                z.dendrite=ref if ref_field is None else WidenedDendrite(ref,torch.as_tensor(ref_field,dtype=ref.w_syn.dtype),seed=seed+135031+i,gain=gain(ref_field),pretrained=states[i])
            ref_second=collect(row)
            restore();stock_trace=collect(row)
            results.append(dict(refreshed=refreshed,old_prefix_exact=same(first,ref_first),post_reference_exact=same(second,ref_second),field_changed=bool(ref_field is not None and not np.array_equal(ref_field,row['field'])),spike_changed_vs_stock=bool(not np.array_equal(first[0],stock_trace[0])),branch_rms_vs_stock=float(np.sqrt(np.mean((first[2]-stock_trace[2])**2)))))
        return dict(seed=seed,qualified=True,total_joint_held=len(held),evaluated=len(results),support=len(support),warm_ticks=64,warm_spikes=warm_spikes,physical_ticks=physical,local_branch_ticks=local,rollback_exact=True,results=results)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (128101,128111):
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);native=Native(a.assets,seed);g,o,l,s,h,p0=prepare(seed,cache,users,native);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,g,o,l,s,h,p0);out.append(z);print(z,flush=True)
        finally:core.close()
        a.out.write_text(json.dumps(dict(scope='actual warm Flat joint physical-domain source and cue evidence, native rich afferent refresh or withdrawal; no decoded speech',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out,complete=len(out)==2),indent=2,sort_keys=True)+'\n')
