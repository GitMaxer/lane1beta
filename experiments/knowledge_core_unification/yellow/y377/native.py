"""Fresh matched native lexical source route on live monotone source M."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256
from ..y286.bridge import qualified
from ..y295.native import pack
from ..y329.native import TRAIN,HELD
from ..y338.gateway import target
from ..y365.session import MonotoneSession
from ..y376.session import PureRouted as Routed
from ..y376.tokenizer import encode
SEEDS=(24611,24613,24617)
NOVEL=('Please give the recorded findings of {}?','Summarize your observations for {}.')

def native(core,seed,torch):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False;core.external_scco_epoch=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate());start=int(core.chemistry.tick)
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert digest()==pin
    w=world(seed+20000,8);mem=Memory.acquire(w.body,('sense',),width=256,seed=seed);large=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    names=sorted(w.states);keys={s:(*HOME,'sense','agent',s,'patient') for s in names};truth={}
    for s,k in keys.items():
        p,q=qualified(mem,k);assert (p,q)==qualified(large,k);truth[s]=dict(key=k,proof=p,pins=q,target=target(factual(w.body,_probe(k)).paired).tolist())
    arms={}
    for name in ('reference','routed'):
        restore();a=MonotoneSession(core,mem);assert a._native==pin;tr=[];rd=[];training={k:[] for k in keys.values()}
        for s in names:
            v=truth[s]
            for t in TRAIN:
                r=a.present(core,keys[s],t.format(s),v['proof'],v['pins'],expected_root=a.root,acquire=True,ticks=4)
                tr.append(dict(source=s,text=t.format(s),operator=pack(a.state,'<f8')['sha256'],**r));training[keys[s]].append(r['ids'])
        M=pack(a.state,'<f8');router=Routed(a,training) if name=='routed' else None
        for s in names:
            for t in (*HELD,*NOVEL):
                text=t.format(s)
                if router is None:
                    v=truth[s];r=a.present(core,keys[s],text,v['proof'],v['pins'],expected_root=a.root,acquire=False,ticks=4)
                else:r=router.read(core,text,4)
                if r is None:raise RuntimeError('fixed known route refused without tick: '+s)
                rd.append(dict(source=s,text=text,**r))
        assert int(core.chemistry.tick)==start+192 and M==pack(a.state,'<f8')
        arms[name]=dict(training=tr,read=rd,M=M,owner_after=digest())
    assert arms['reference']['owner_after']==arms['routed']['owner_after']
    for section in ('training','read'):
        for r,z in zip(arms['reference'][section],arms['routed'][section],strict=True):
            assert all(r[k]==z[k] for k in ('source','text','key','ids','cue_input','input','rows','first','feature','prediction'))
    # Actual native tokenizer output on unknown literal / ambiguous / suffix / boundary.
    tests=[]
    for s in ('held-99','held-101','unknown-4','unseen-73'):tests.append(('unknown',f'Report the observed status for {s}.'))
    for i,s in enumerate(names):
        tests.append(('ambiguous',f'Report the observed status for {s} and {names[(i+1)%len(names)]}.'))
        tests.append(('suffix',f'Report the observed status for {s}x.'))
        tests.append(('unseen_boundary',f'Please explain about {s}.'))
    refusals=[];extra_ticks=0
    def control_state():
        snap=core.export_runtime_state(reuse_tensors=True,versions={});full=data_sha256(snap);cache=data_sha256(snap.pop('bpe_cache'));phys=data_sha256(snap)
        return dict(full=full,bpe_cache=cache,physics=phys,tick=int(core.chemistry.tick),root=a.root)
    for kind,text in tests:
        before=control_state();ids=list(map(int,encode(text)));got=router.read(core,text,4);after=control_state()
        if got is None:
            assert before['tick']==after['tick'] and before['root']==after['root']
            if before['full']!=after['full']:print('REFUSED_CACHE_OR_STATE_CHANGE',seed,kind,text,before['physics']==after['physics'],before['bpe_cache']==after['bpe_cache'],flush=True)
        else:
            assert after['tick']==before['tick']+4 and before['root']==after['root']
            extra_ticks+=4
            got=dict(source=got['key'][5],text=text,**got)
            print('FALSE_CONTROL_ROUTE',seed,kind,text,got['source'],flush=True)
        refusals.append(dict(kind=kind,text=text,ids=ids,accepted=got is not None,receipt=got,before=before,after=after))
    s=names[-1];w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
    before=(digest(),int(core.chemistry.tick),a.root)
    try:router.read(core,HELD[0].format(s),4)
    except ValueError:pass
    else:raise AssertionError('stale memory accepted')
    assert before==(digest(),int(core.chemistry.tick),a.root)
    mem=mem.refresh();delta=router.refresh(mem);assert before[:2]==(digest(),int(core.chemistry.tick));newroot=a.root
    removed_text=HELD[0].format(s);removed_ids=list(map(int,encode(removed_text)))
    assert router.read(core,removed_text,4) is None and before[:2]==(digest(),int(core.chemistry.tick)) and newroot==a.root
    other=names[0];other_ids=list(map(int,encode(HELD[0].format(other))));assert router._resolver.route(other_ids)[0]==keys[other]
    retained=pack(a.state,'<f8');restore()
    return dict(seed=seed,native_owner=pin,start=start,truth=truth,arms=arms,physical_ticks=384+extra_ticks,matched_ticks=384,extra_control_ticks=extra_ticks,refusals=refusals,revision=dict(source=s,delta=delta,retained=retained,removed_ids=removed_ids,other=other,other_ids=other_ids,stale_refused=True),rollback_exact=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    from ziwago.cortex.moe_cortex import ZoneEventFrame
    if "basal_compartment_by_zone" not in ZoneEventFrame.__dataclass_fields__:raise RuntimeError('requires isolated Y354 patch, never reviewed source modification')
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:out=native(core,a.seed,torch)
    finally:core.close()
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(a.seed,len(out['refusals']),out['revision']['delta'])
if __name__=='__main__':main()
