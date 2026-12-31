"""Controlled directed sensory witness, using real native Flat physical ticks."""
import argparse,hashlib,json,subprocess,time,itertools
from pathlib import Path
import torch
from fixtures import FAMILIES,CALIBRATION,WITNESSES,EVALUATION,active,passive
from witness import candidate_set,pair_majority,choose
from certificate import canonical_certificate
from admission import decide
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.query_preparation import build_ordered_residual

PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def digest(x):return hashlib.sha256(x).hexdigest()
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def unit(x):return torch.nn.functional.normalize(x,p=2,dim=0)
def clock(c):return [int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
def encoded(c,s):return tuple(c.encode_text(s))
def source_vec(c,ids):return unit(c.compute_stimulus_vec64(list(ids)))
def make_core(a,seed):
    c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    return c
@torch.no_grad()
def physical(c,x):
    before=clock(c);out=c.life.tick(c,x,hippocampal_learning_override=False);after=clock(c)
    assert [b-a for a,b in zip(before,after)]==[1,1,1]
    frames=out.zone_event_frames;assert len(frames)==1 and int(frames[0].tick_id)==after[0]
    observed=c.life.action_context.detach().clone()
    assert torch.equal(observed,x)
    return observed,dict(tick=after[0],input_sha=thash(x),context_sha=thash(observed),router_sha=thash(frames[0].router_input),spikes_sha=thash(frames[0].spikes_by_zone),mesh_sha=thash(frames[0].mesh_activity),zones=list(map(int,frames[0].active_zone_ids)))
def perturb(x,mag,g):
    if mag==0:return x
    z=torch.randn(x.shape,generator=g);z=unit(z-torch.dot(x,z)*x)
    return unit(x+mag*z)
@torch.no_grad()
def collect(c,seed,fi,p):
    groups={}
    for mag in (0,1,2):
        group=[]
        for wi,(a,b) in enumerate(WITNESSES):
            ids=encoded(c,passive(a,p,b)) # text-only witness, no paired active view
            # Synthetic external instrument creates two ordered source/destination
            # pulses; scorer receives only IDs of alternate text + captured vectors.
            pulses=[source_vec(c,encoded(c,' '+s)) for s in (a,b)]
            g=torch.Generator().manual_seed(20261229+seed*10000+fi*100+wi*10+mag)
            observed=[];frames=[]
            for x in pulses:
                y,f=physical(c,perturb(x,mag,g));observed.append(y.tolist());frames.append(f)
            group.append(dict(event_id=f'{seed}:{fi}:{wi}',ids=ids,observed=observed,frames=frames))
        groups[mag]=group
    return groups
def controls(groups):
    clean=groups[0]
    out={}
    for k in range(6):
        out[f'reversed_{k}']=[dict(o,observed=o['observed'][::-1]) if i<k else o for i,o in enumerate(clean)]
    out['noise_1']=groups[1];out['noise_2']=groups[2]
    out['erased_order']=[dict(o,observed=[unit(torch.tensor(o['observed']).mean(0)).tolist()]*2) for o in clean]
    out['missing']=clean[:3]
    out['duplicate']=[clean[0]]*5
    return out
def orient(m,core,v,p):
    if m is None:return 'abstain'
    a,b=EVALUATION[0]
    ca=canonical_certificate(encoded(core,active(a,v,b)),[m])
    good=canonical_certificate(encoded(core,passive(a,p,b)),[m])
    wrong=canonical_certificate(encoded(core,passive(b,p,a)),[m])
    if ca is not None and ca==good and ca!=wrong:return 'correct'
    if ca is not None and ca==wrong and ca!=good:return 'wrong'
    return 'unresolved'
def scorer(c,slots,o):
    pred=[source_vec(c,x) for x in slots];obs=[unit(torch.tensor(x)) for x in o['observed']]
    return [[float(torch.dot(x,y)) for y in obs] for x in pred]
def bank_state(ro):
    return [thash(getattr(ro,k)) for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','w_episode_trace','w_episode_trace_len','sdr_column_usage')]
@torch.no_grad()
def bank_case(c,seed,m,texts,labels):
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=seed+1405)
    keys=[];raw_rows=[];known=[];rows=[]
    for text,label in zip(texts,labels):
        ids=encoded(c,text);cert=canonical_certificate(ids,[m]) if m is not None else None
        use=ids if cert is None else cert[1];raw=source_vec(c,use)
        q=raw if cert is None else unit(build_ordered_residual(c,c.decode_tokens(list(use)),raw,token_ids=list(use))[0])
        sims=(ro.w_ca3_attractors@q).tolist();raw_sims=[float(torch.dot(x,raw)) for x in raw_rows]
        d=decide(use,keys,sims)
        action=d.action
        if use not in keys and any((cert is None or not old) and s>=.985 for old,s in zip(known,raw_sims)):
            action='defer_uncertified_overlap';idx=None
        else:idx=d.pole
        before=bank_state(ro)
        if idx is not None:
            content=c.clause_content_ids(list(use)) or list(use)
            actual=ReadoutBanks._imprint_ca3_pole(ro,q,content,[label],1.5);assert actual==idx
            status=ro.register_episode_trace(idx,[label,50256])
            if action=='allocate':keys.append(use);raw_rows.append(raw.clone());known.append(cert is not None)
        else:
            status=None;assert before==bank_state(ro)
        rows.append(dict(text=text,ids=ids,key=use,cert=cert,action=action,index=idx,status=status,before=before,after=bank_state(ro)))
    i,j=[x['index'] for x in rows]
    return dict(rows=rows,shared=i==j,distinct=j is not None and i!=j,deferred=j is None,old_intact=ro.episode_trace(i)==[labels[0],50256])
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    results=[];captures=[];bank=[];ticks=0;t=time.monotonic()
    for seed in (71,72):
        core=make_core(a,seed);assert clock(core)==[0,0,0]
        for fi,(v,p) in enumerate(FAMILIES):
            groups=collect(core,seed,fi,p);captures.append(dict(seed=seed,family=fi,groups=groups))
            assert int(core.spiking_language_loop.total_updates)==0
            for k in range(6):
                pairs=[(encoded(core,active(x,v,y)),encoded(core,passive(y,p,x) if i<k else passive(x,p,y))) for i,(x,y) in enumerate(CALIBRATION)]
                candidates=candidate_set(pairs);majority=pair_majority(candidates)
                decisions={};license_maps={}
                for variant,obs in controls(groups).items():
                    m,rows,status=choose(candidates,obs,lambda s,o:scorer(core,s,o));license_maps[variant]=m
                    decisions[variant]=dict(orientation=orient(m,core,v,p),status=status,selected=m,rows=rows)
                results.append(dict(seed=seed,family=fi,corrupted_train=k,pairs=pairs,candidates=candidates,pair_majority=orient(majority,core,v,p),decisions=decisions))
                for policy,m in (('pair_majority',majority),('witness_clean',license_maps['reversed_0']),('witness_reversed_all',license_maps['reversed_5'])):
                    for h,(x,y) in enumerate(EVALUATION):
                        for kind,text,label in [('equivalent',passive(x,p,y),4077),('contrast',passive(y,p,x),7872)]:
                            r=bank_case(core,seed,m,(active(x,v,y),text),(4077,label))
                            bank.append(dict(seed=seed,family=fi,corrupted_train=k,policy=policy,heldout=h,kind=kind,orientation=orient(m,core,v,p),**r))
            print(seed,v,'clock',clock(core),'elapsed',round(time.monotonic()-t,2),flush=True)
        assert clock(core)==[90,90,90] and int(core.spiking_language_loop.total_updates)==0
        ticks+=clock(core)[0]
    out=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,fixture_sha256=digest(Path(__file__).with_name('fixtures.py').read_bytes()),plan_sha256=digest(Path(__file__).with_name('PLAN.md').read_bytes()),torch_version=torch.__version__,physical_ticks=ticks,sll_updates=0,captures=captures,calibrations=results,bank=bank,elapsed=time.monotonic()-t)
    with a.out.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(results),len(bank),ticks,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
