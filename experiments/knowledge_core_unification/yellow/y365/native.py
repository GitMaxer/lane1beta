"""Matched live sessions with native basal witness in isolated patched source."""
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
from ..y357.session import Session
from .session import MonotoneSession
SEEDS=(24301,24303,24307)

def native(core,seed,torch):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False;core.external_scco_epoch=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate());start=int(core.chemistry.tick)
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert digest()==pin
    w=world(seed+20000,8);mem=Memory.acquire(w.body,('sense',),width=256,seed=seed);large=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    names=sorted(w.states);keys={s:(*HOME,'sense','agent',s,'patient') for s in names};groups=dict(old=names[:4],new=names[4:]);truth={}
    for s,k in keys.items():
        p,q=qualified(mem,k);assert (p,q)==qualified(large,k);truth[s]=dict(key=k,proof=p,pins=q,target=target(factual(w.body,_probe(k)).paired).tolist())
    arms={}
    for name,cls in (('reference',Session),('candidate',MonotoneSession)):
        restore();a=cls(core,mem);assert a._native==pin;phases={}
        for part in ('old','new'):
            tr=[];rd=[]
            for s in groups[part]:
                v=truth[s]
                for t in TRAIN:
                    r=a.present(core,keys[s],t.format(s),v['proof'],v['pins'],expected_root=a.root,acquire=True,ticks=4)
                    tr.append(dict(source=s,text=t.format(s),operator=pack(a.state,'<f8')['sha256'],**r))
            for s in (groups['old'] if part=='old' else names):
                v=truth[s]
                for t in HELD:
                    r=a.present(core,keys[s],t.format(s),v['proof'],v['pins'],expected_root=a.root,acquire=False,ticks=4);rd.append(dict(source=s,text=t.format(s),**r))
            phases[part]=dict(training=tr,read=rd,M=pack(a.state,'<f8'))
        assert int(core.chemistry.tick)==start+160
        arms[name]=dict(phases=phases,owner_after=digest())
    assert arms['reference']['owner_after']==arms['candidate']['owner_after']
    for part in ('old','new'):
        for section in ('training','read'):
            for r,z in zip(arms['reference']['phases'][part][section],arms['candidate']['phases'][part][section],strict=True):
                assert all(r[k]==z[k] for k in ('source','text','ids','cue_input','input','rows','first','feature'))
    s=groups['new'][-1];v=truth[s];before=(digest(),int(core.chemistry.tick),a.root);oldplan=a._M.issue();body=w.body
    body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
    refusals=[]
    def reject(label,f):
        current=(digest(),int(core.chemistry.tick),a.root)
        try:f()
        except (ValueError,AssertionError):pass
        else:raise AssertionError(label+' accepted')
        assert current==(digest(),int(core.chemistry.tick),a.root);refusals.append(label)
    reject('stale generation',lambda:a.present(core,keys[s],HELD[0].format(s),v['proof'],v['pins'],expected_root=a.root,acquire=False))
    mem=mem.refresh();delta=a.refresh(mem);retained=pack(a.state,'<f8')
    assert before[:2]==(digest(),int(core.chemistry.tick));newp,newps=qualified(mem,keys[s]);assert newp!=v['proof']
    reject('old proof',lambda:a.present(core,keys[s],TRAIN[0].format(s),v['proof'],v['pins'],expected_root=a.root,acquire=True))
    reject('stale plan',lambda:a._M.predict(keys[s],np.eye(256)[0],oldplan))
    r=a.present(core,keys[s],TRAIN[0].format(s),newp,newps,expected_root=a.root,acquire=True,ticks=4);r=dict(source=s,text=TRAIN[0].format(s),**r)
    assert int(core.chemistry.tick)==start+164;M=pack(a.state,'<f8');restore()
    return dict(seed=seed,native_owner=pin,start=start,truth=truth,groups=groups,arms=arms,physical_ticks=324,revision=dict(source=s,delta=delta,retained=retained,reacquire=r,M=M,refusals=refusals),rollback_exact=True)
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
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(a.seed,out['revision']['delta'],out['revision']['refusals'])
if __name__=='__main__':main()
