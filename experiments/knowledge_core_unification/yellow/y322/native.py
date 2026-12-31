"""Exact Y313 replay with a passive native pyramidal comparator observer."""
import argparse,base64,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import interact
from ziwago.organism.trainer_handoff import data_sha256
from ..y276.bank import canonical
from ..y295.native import QUERIES,pack,unpack
SEEDS=(22201,22203,22207)
ARMS=('cue','address','sham','swap')
def address(key,salt=None):
    b=sha256(b'Y313-address-v1\0'+canonical([tuple(key),salt])).digest()
    q=np.unpackbits(np.frombuffer(b,dtype='u1'),bitorder='little')[:64].astype(float)
    return (2*q-1)/8.

def native(core,seed,torch,reference,checkpoint=None):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def arr(t):return t.detach().float().cpu().contiguous().numpy().copy()
    w=world(seed+20000,8);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist()
    truth={}
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');f=factual(body,_probe(key));a=m.recover(key);b=large.recover(key)
        assert f.evidence.status=='observed' and a[0]==b[0]=='recovered' and not f.conflict_mask
        truth[s]=dict(key=key,pins=list(f.evidence.pins),address=address(key).tolist())
    base=core.export_runtime_state();pin=digest();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate());start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert digest()==pin
    manifest=json.loads(json.dumps(dict(seed=seed,owner=pin,clock=start,truth=truth,names=names,memory256=m.generation,memory512=large.generation,protocol='Y313-v1'),sort_keys=True,allow_nan=False))
    manifest['protocol']='Y322-v1'
    assert {k:v for k,v in manifest.items() if k!='protocol'}=={k:v for k,v in reference['manifest'].items() if k!='protocol'}
    result=dict(manifest=manifest,arms={})
    if checkpoint is not None and checkpoint.exists():
        saved=json.loads(checkpoint.read_text());assert saved['manifest']==manifest;result=saved
    def save():
        if checkpoint is not None:
            tmp=checkpoint.with_suffix('.tmp');tmp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False));tmp.replace(checkpoint)
    for arm in ARMS:
        if arm in result['arms']:continue
        rows=[]
        for i,s in enumerate(names):
            for j,text0 in enumerate(QUERIES):
                if arm=='swap' and j==0:continue
                restore();text=text0.format(s);ids=list(map(int,core.encode_text(text)));cue=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float)
                chosen=names[(i+1)%len(names)] if arm=='swap' else s
                code=address(truth[chosen]['key'],j if arm=='sham' else None);x=cue if arm=='cue' else interact(cue,code,.75)
                np.testing.assert_allclose(np.linalg.norm(x),np.linalg.norm(cue),rtol=0.,atol=2e-6)
                if arm!='cue':np.testing.assert_allclose(float(x@cue/(np.linalg.norm(cue)**2)),np.sqrt(1-.75**2),rtol=0.,atol=2e-6)
                a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);states=[];winners=[];first=None;lanes={k:[] for k in ('basal','apical','gaba','refractory','voltage','threshold','spikes','gate','final')};active=[]
                for t in range(4):
                    calls={}
                    pools=[col.pyr for col in core.moe_cortex.columns]
                    originals=[]
                    for cid,pool in enumerate(pools):
                        original=pool.step;had='step' in vars(pool);old=vars(pool).get('step')
                        originals.append((pool,had,old))
                        def observe(*args,_cid=cid,_pool=pool,_old=original,**kwargs):
                            assert _cid not in calls
                            before=arr(_pool.refr).reshape(-1);g=[]
                            for i,k in enumerate(('g_ampa','g_nmda','g_gaba')):
                                v0=args[i] if len(args)>i else kwargs[k];g.append(arr(v0).reshape(-1))
                            out=_old(*args,**kwargs)
                            calls[_cid]=dict(basal=g[0],apical=g[1],gaba=g[2],refractory=before,voltage=arr(out.v_s_pre_reset).reshape(-1),threshold=arr(out.theta_eff).reshape(-1),spikes=arr(out.s).reshape(-1))
                            return out
                        pool.step=observe
                    try:
                        o=core._single_tick_cortical_step(a,hippocampal_learning_override=False);f=o.zone_event_frames[-1]
                    finally:
                        for pool,had,old in originals:
                            if had:pool.step=old
                            else:del pool.step
                    v=arr(f.mesh_activity).reshape(128);n=int(torch.count_nonzero(f.mesh_final_source>=0).item());states.append(v);winners.append(n)
                    ids0=list(map(int,f.active_zone_ids));assert set(calls)==set(ids0);active.append(ids0)
                    for k in ('basal','apical','gaba','refractory','voltage','threshold','spikes'):
                        x0=np.zeros((2,128),dtype='<f4')
                        for cid,q0 in calls.items():
                            assert q0[k].shape==(128,);x0[cid]=q0[k]
                        lanes[k].append(x0.reshape(-1))
                    np.testing.assert_array_equal(lanes['spikes'][-1],arr(f.spikes_by_zone).reshape(-1))
                    lanes['gate'].append(arr(f.zone_weights).reshape(-1));lanes['final'].append(arr(f.mesh_final_source).reshape(-1))
                    if n and first is None:first=t
                assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+4,start[1]+4)
                q=dict(source=s,address_source=chosen,pins=truth[s]['pins'],address_pins=truth[chosen]['pins'],query_index=j,cue=text,ids=ids,cue_input=pack(cue),input=pack(x),raw=pack(np.stack(states)),winners=winners,first=first)
                r=reference['arms'][arm][len(rows)];assert json.loads(json.dumps(q,sort_keys=True,allow_nan=False))==r
                q['lanes']={k:pack(np.stack(v),'<i4' if k=='final' else '<f4') for k,v in lanes.items()};q['active']=active;rows.append(q)
        result['arms'][arm]=rows;save();print(seed,arm,len(rows),flush=True)
    restore();return dict(**result,physical_ticks=352,rollback_exact=True,no_native_training=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    checkpoint=a.out.with_suffix('.partial.json')
    try:c=native(core,a.seed,torch,json.loads(a.reference.read_text())['capture'],checkpoint)
    finally:core.close()
    out=dict(scope='Y313 exact replay passive existing pyramidal comparator evidence; no fact or training',assets=ASSETS,torch=torch.__version__,capture=c)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(a.out)
    if checkpoint.exists():checkpoint.unlink()
if __name__=='__main__':main()
