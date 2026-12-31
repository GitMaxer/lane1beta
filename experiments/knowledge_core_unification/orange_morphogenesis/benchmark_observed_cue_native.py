"""M144 observed new cue cooccurrence becomes a live native afferent.
Geometry, physical inventory and trained synapses frozen before cue
transactions. Matched and mispaired observations use same source/dose.
Independent HELD frames qualify a candidate set; no target label input.
Physical sham and teacher are separate diagnostic arms.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import numpy as np
import torch
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters
from .physical_domain_inventory import build_geometry,empty,add
from .prepared_physical_domains import DomainAuthority
from .cue_domain_ledger import empty as empty_ledger,attach
from .prepared_cue_domain_ledger import CueAuthority
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD
from .local_dendritic_intervention import unit,pin
from .joint_domain_field_lease import begin_joint,qualify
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
        if out is not None:o=out;admitted.append((source,participant,code,x0,y0))
    op=o.digest();kw=dict(expected_geometry=gp,expected_owner=op)
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD));features={p:np.asarray(feature(n.views(tuple(n.ids(p))),'position_map')) for p in phrases}
    l=empty_ledger(geom,o,**kw);support=[];fresh=[];base_people=set(map(str,parts['support'][:4]))
    for i,(source,participant,code,x0,y0) in enumerate(admitted):
        if participant in base_people:
            p=FORMS[code][i%3];l=attach(geom,o,l,source,features[p],**kw,expected_ledger=l.digest());v=next(z for z in o.observations if z.source==source);f=o.field(v.domain)
            if f is not None:support.append(dict(cue=features[p],field=np.asarray(f),teacher=(x0+y0)*.5))
        else:fresh.append((source,participant,code,x0,y0))
    fresh.sort(key=lambda z:(z[2],z[1]));codes=list(PHRASES);wrong_code={c:codes[(i+7)%len(codes)] for i,c in enumerate(codes)}
    tx={m:[(source,x0,y0,features[FORMS[code if m=='matched' else wrong_code[code]][6]]) for source,_,code,x0,y0 in fresh] for m in ('matched','mispaired')}
    held=[dict(cue=features[FORMS[code][6]],oldcue=features[FORMS[code][0]],x=x0,y=y0,teacher=(x0+y0)*.5,participant=participant) for code,x0,y0,participant in zip(hc,h,j,hg)]
    return geom,o,l,support,tx,held,[features[p] for p in CAL_BAD],[features[p] for p in HELD_BAD]

def run(core,seed,geom,o,l,support,tx,held,calbad,heldbad):
    if len(support)<4 or not tx['matched']:return dict(seed=seed,qualified=False)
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
        init=expanded(d,256,seed+144031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+144131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(row,row['teacher'])) for row in support];local+=len(t)
        for _ in range(12):
            for row,y in zip(support,t):train_branch(init,aff(row,row['field']),y,eta=.02);local+=1
        states.append((init.mask[64:].clone(),init.w_syn[:,64:].clone()));teacher_states.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
    gp=geom.digest();op=o.digest();lp=l.digest();kw=dict(expected_geometry=gp,expected_owner=op);ck=dict(**kw,expected_ledger=lp);da=DomainAuthority(geom,o,**kw);dp=da.pin()
    ca={m:CueAuthority(geom,o,l,**ck) for m in ('before','matched','mispaired')};full=dict(min_support=-1.,temp=.05,max_candidates=3)
    # Fixed conservative threshold from the maximum negative support in
    # every prospective arm, independent CAL negatives only (not HELD).
    initial=ca['matched'].pin()
    for m in ('matched','mispaired'):
        p=ca[m].observe_batch(tx[m],expected_pin=ca[m].pin());assert p.geometry==gp and p.inventory==op and p.generation==1
    candidates=[a.query(p,expected_pin=a.pin(),**full) for a in ca.values() for p in calbad];tops=[z.support for z in candidates if z is not None];gate=min(1.,float(np.nextafter(max(tops),np.inf))) if tops else 1.;policy=dict(min_support=gate,temp=.05,max_candidates=3)
    def joint(a,row,cue):
        r=da.admit(row['x'],row['y'],expected_pin=dp);q=a.query(cue,expected_pin=a.pin(),**policy);f=qualify(da,a,r,q,row['x'],row['y'],cue,domain_pin=dp,cue_pin=a.pin());return r,q,f
    counts={m:dict(new=0,old=0,negative=sum(a.query(z,expected_pin=a.pin(),**policy) is not None for z in heldbad)) for m,a in ca.items()};old=[];new=[]
    for row in held:
        zs={m:joint(a,row,row['cue']) for m,a in ca.items()};os={m:joint(a,row,row['oldcue']) for m,a in ca.items()}
        for m in ca:counts[m]['new']+=int(zs[m][2] is not None);counts[m]['old']+=int(os[m][2] is not None)
        if zs['before'][2] is None and zs['matched'][2] is not None:new.append((row,zs))
        if os['before'][2] is not None and os['matched'][2] is not None:
            assert os['before'][2]==os['matched'][2];old.append((row,os))
    pc=0;ticks=8;rand=np.random.default_rng(seed+144000);perm=rand.permutation(256);sign=rand.choice((-1,1),size=256)
    def collect(row,cue,mode,zs):
        nonlocal pc
        restore();lease=None
        if mode in ca:
            r,q,f=zs[mode]
            if f is not None:
                lease=begin_joint(columns,da,ca[mode],r,q,row['x'],row['y'],cue,seed=seed+144031,gain=gain(f),pretrained=states);assert lease is not None
            else:
                assert begin_joint(columns,da,ca[mode],r,q,row['x'],row['y'],cue,seed=seed+144031,gain=1.,pretrained=states) is None
        else:
            f=np.asarray(zs['matched'][2]);z=f[perm]*sign if mode=='sham' else row['teacher'] if mode=='teacher' else f
            w=teacher_states if mode=='teacher' else states
            for i,c in enumerate(columns):c.dendrite=WidenedDendrite(stock[i],torch.as_tensor(z,dtype=stock[i].w_syn.dtype),seed=seed+144031+i,gain=gain(f if mode=='sham' else z),pretrained=w[i])
        theta=[pin(c.dendrite.w_syn) for c in columns];s=[];m=[];v=[];x=torch.as_tensor(cue,dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            if lease is not None:assert lease.enforce(row['x'],row['y'],cue)
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[pin(c.dendrite.w_syn) for c in columns];pc+=ticks
        return tuple(np.stack(t) for t in (s,m,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    results=[];olds=[]
    try:
        # Fixed earliest eligible observations, without using any physical
        # outcome. Counts above include every independent held pair.
        for row,zs in new[:6]:
            traces={m:collect(row,row['cue'],m,zs) for m in ('before','matched','mispaired','reference','sham','teacher')}
            t=traces['teacher'];d={}
            for m in ('before','matched','mispaired','sham'):
                a=traces[m];d[m]=dict(spike_hamming=float(np.mean(a[0]!=t[0])),mesh_mse=float(np.mean((a[1]-t[1])**2)),branch_mse=float(np.mean((a[2]-t[2])**2)))
            results.append(dict(exact_reference=same(traces['matched'],traces['reference']),spike_change=not np.array_equal(traces['before'][0],traces['matched'][0]),branch_rms=float(np.sqrt(np.mean((traces['before'][2]-traces['matched'][2])**2))),mispair_qualified=zs['mispaired'][2] is not None,metrics=d))
        for row,os in old[:6]:olds.append(same(collect(row,row['oldcue'],'before',os),collect(row,row['oldcue'],'matched',os)))
        assert ca['matched'].query(held[0]['cue'],expected_pin=initial,**policy) is None
        return dict(seed=seed,qualified=True,support=len(support),new_observations=len(tx['matched']),held=len(held),counts=counts,newly_qualified=len(new),old_joint_retained=len(old),old_exact=sum(olds),old_evaluated=len(olds),results=results,physical_ticks=pc,warm_ticks=64,warm_spikes=warm_spikes,local_branch_ticks=local,rollback_exact=True,shared_geometry_inventory_unchanged=all(a.pin().inventory==op and a.pin().geometry==gp for a in ca.values()))
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (128101,128111,128121):
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);native=Native(a.assets,seed);args=prepare(seed,cache,users,native);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,*args);out.append(z);print(z,flush=True)
        finally:core.close()
        result=dict(scope='observed cue acquisition changes live native synaptic field at frozen physical inventory and trained weights, matched/mispaired/sham controls, no language decode',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out,complete=len(out)==3);tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
