"""Continuous source-neutral native comparator feedback, no knowledge writes."""
from __future__ import annotations
import argparse,json,random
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
from ..y295.native import QUERIES,pack
from ..y313.native import address
SEEDS=(23201,23203,23207)
ARMS=('static','address','off','sham')

from ..y327.sparse import selected
from ..y286.bridge import qualified
from ..y329.native import TRAIN,HELD
from .controller import next_gap,increment

def native(core,seed,torch,checkpoint=None):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    core.moe_cortex.capture_zone_afferents=True
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def arr(t):return t.detach().float().cpu().contiguous().numpy().copy()
    base=core.export_runtime_state();pin=digest();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate());start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert digest()==pin
    w=world(seed+20000,12);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();anchors=names[:4];subjects=names[4:];truth={}
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');f=factual(body,_probe(key));a=m.recover(key);b=large.recover(key)
        assert f.evidence.status=='observed' and a[0]==b[0]=='recovered' and not f.conflict_mask
        proof,pins=qualified(m,key);assert (proof,pins)==qualified(large,key)
        truth[s]=dict(key=key,pins=list(pins),proof=proof,address=address(key).tolist())
    shifts=None;amplitudes=None
    def set_shift():
        for p,delta in zip([col.pyr for col in core.moe_cortex.columns],shifts,strict=True):
            theta=p.theta+float(delta);c=p.cfg
            if torch.any((theta<c.theta-c.theta_homeostasis_limit)|(theta>c.theta+c.theta_homeostasis_limit)):
                raise ValueError('threshold outside native bounds')
            p.theta.copy_(theta)
    previous=[0.,0.]
    def observed_tick(a,drive,full=False,feedback=False):
        theta_before=[arr(col.pyr.theta).reshape(128) for col in core.moe_cortex.columns]
        requested=increment(previous,feedback)
        theta_bounds=[]
        for cid,col in enumerate(core.moe_cortex.columns):
            pool=col.pyr;cfg=pool.cfg;lo=cfg.theta-cfg.theta_homeostasis_limit;hi=cfg.theta+cfg.theta_homeostasis_limit;theta_bounds.append([float(lo),float(hi)])
            if feedback:pool.theta.copy_((pool.theta+requested[cid]).clamp(lo,hi))
        theta_after=[arr(col.pyr.theta).reshape(128) for col in core.moe_cortex.columns]
        calls={};originals=[]
        for cid,col in enumerate(core.moe_cortex.columns):
            pool=col.pyr;original=pool.step;had='step' in vars(pool);old=vars(pool).get('step')
            originals.append((pool,had,old))
            def observe(*args,_cid=cid,_pool=pool,_old=original,**kwargs):
                assert _cid not in calls
                before=arr(_pool.refr).reshape(-1);basal=arr(args[0] if args else kwargs["g_ampa"]).reshape(-1);out=_old(*args,**kwargs)
                calls[_cid]=(arr(out.v_s_pre_reset).reshape(-1),arr(out.theta_eff).reshape(-1),before,arr(out.s).reshape(-1),basal)
                return out
            pool.step=observe
        column_originals=[]
        if drive is not None:
            for cid,col in enumerate(core.moe_cortex.columns):
                old=col.step;had='step' in vars(col);saved=vars(col).get('step')
                column_originals.append((col,had,saved))
                def with_drive(*args,_cid=cid,_old=old,**kwargs):
                    assert 'role_vsa_basal_drive' not in kwargs
                    ff=args[0] if args else kwargs['x_ff']
                    shape=(ff.shape[0],128) if ff.ndim==2 else (1,128)
                    d=ff.new_zeros(shape);d[:,drive[_cid]]=float(amplitudes[_cid])
                    return _old(*args,role_vsa_basal_drive=d,**kwargs)
                col.step=with_drive
        try:
            o=core._single_tick_cortical_step(a,hippocampal_learning_override=False);f=o.zone_event_frames[-1]
        finally:
            for col,had,old in column_originals:
                if had:col.step=old
                else:del col.step
            for pool,had,old in originals:
                if had:pool.step=old
                else:del pool.step
        ids=list(map(int,f.active_zone_ids));assert set(calls)==set(ids)
        lanes={k:np.zeros((2,128),dtype='<f4') for k in ('voltage','threshold','refractory','spikes','basal')}
        for c,values in calls.items():
            for k,v in zip(lanes,values,strict=True):assert v.shape==(128,);lanes[k][c]=v
        np.testing.assert_array_equal(lanes['spikes'].reshape(-1),arr(f.spikes_by_zone).reshape(-1))
        raw=arr(f.mesh_activity).reshape(128);src=f.mesh_final_source.detach().cpu().numpy().reshape(128).copy();n=int(np.sum(src>=0))
        assert f.zone_afferents is not None
        aff=arr(f.zone_afferents).reshape(128);nxt=[0.,0.]
        for cid in ids:
            nxt[cid]=next_gap(lanes['voltage'][cid],lanes['threshold'][cid],lanes['refractory'][cid])
        previous[:]=nxt
        return dict(tick=int(f.tick_id),raw=pack(raw),afferent=pack(aff),sources=pack(src,'<i4'),current_events=n,active=ids,lanes={k:pack(v) for k,v in lanes.items()},feedback=dict(enabled=feedback,requested=requested,previous_gap_next=nxt,bounds=theta_bounds,before=pack(theta_before),after=pack(theta_after),after_native=pack([arr(col.pyr.theta).reshape(128) for col in core.moe_cortex.columns])))
    def present(mode,arm,s,j,chosen):
        restore();previous[:]=[0.,0.]
        if mode=='shifted':
            set_shift();assert digest()==shift_pin
        text=QUERIES[j].format(s);ids=list(map(int,core.encode_text(text)));cue=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float);x=interact(cue,address(truth[s]['key']),.75)
        np.testing.assert_allclose(np.linalg.norm(x),np.linalg.norm(cue),rtol=0.,atol=2e-6)
        a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);drive=None if mode=='stock' or arm=='off' else [selected(truth[chosen]['key'],i,j if arm=='sham' else None) for i in range(2)];rows=[observed_tick(a,drive,full=True) for _ in range(4)]
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+4,start[1]+4)
        hit=[i for i,r in enumerate(rows) if r['current_events']>0];first=hit[0] if hit else None
        return dict(source=s,address_source=chosen,pins=truth[s]['pins'],address_pins=truth[chosen]['pins'],query_index=j,cue=text,ids=ids,cue_input=pack(cue),input=pack(x),drive=drive,rows=rows,first=first)
    # First four disjoint anchor observations. Only actual comparator gap is used.
    from ..y295.native import unpack
    cal=[present('stock','address',s,0,s) for s in anchors];gaps=[[],[]];basals=[[],[]]
    for r in cal:
        if r['first'] is None:raise ValueError('missing current anchor event')
        q=r['rows'][r['first']];v=unpack(q['lanes']['voltage']);th=unpack(q['lanes']['threshold']);refr=unpack(q['lanes']['refractory'])
        for cid in q['active']:
            gaps[cid].extend((v[cid]-th[cid])[refr[cid]<=0].astype(float).tolist());basals[cid].extend(unpack(q['lanes']['basal'])[cid][refr[cid]<=0].astype(float).tolist())
    if not all(gaps):raise ValueError('no eligible anchor column')
    shifts=np.clip([np.quantile(a,.9,method='linear') for a in gaps],0.,8.).astype('<f4');amplitudes=np.minimum(1.,.1*np.array([np.median(a) for a in basals])).astype('<f4');assert np.all(amplitudes>0)
    restore();pools=[col.pyr for col in core.moe_cortex.columns];oldtheta=[p.theta.clone() for p in pools];set_shift();shift_pin=digest()
    for p,t in zip(pools,oldtheta,strict=True):p.theta.copy_(t)
    assert digest()==pin
    manifest=json.loads(json.dumps(dict(seed=seed,owner=pin,shifted_owner=shift_pin,only_theta=True,clock=start,anchors=anchors,subjects=subjects,truth=truth,memory256=m.generation,memory512=large.generation,cal=cal,shifts=shifts.tolist(),amplitudes=amplitudes.tolist(),eligible_counts=list(map(len,gaps)),protocol='Y336-v1'),sort_keys=True,allow_nan=False))
    result=dict(manifest=manifest,arms={})
    if checkpoint is not None and checkpoint.exists():
        saved=json.loads(checkpoint.read_text());assert saved['manifest']==manifest;result=saved
    def save():
        if checkpoint is not None:
            tmp=checkpoint.with_suffix('.tmp');tmp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False));tmp.replace(checkpoint)
    def snap():
        return (core.export_runtime_state(),digest(),(torch.random.get_rng_state(),np.random.get_state(),random.getstate()),(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)),previous.copy())
    def restore_state(state):
        core.load_runtime_state(state[0],remove_missing_attributes=True,_transactional=False)
        rng0=state[2];torch.random.set_rng_state(rng0[0]);np.random.set_state(rng0[1]);random.setstate(rng0[2]);previous[:]=state[4];assert digest()==state[1]
    def gate(s):
        p,pins=qualified(m,tuple(truth[s]['key']));assert p==truth[s]['proof'] and canonical(pins)==canonical(truth[s]['pins'])
    for arm in ARMS:
        if arm in result['arms']:continue
        restore();previous[:]=[0.,0.];set_shift();assert digest()==shift_pin
        def exposure(s,templ,chosen=None):
            chosen=s if chosen is None else chosen;gate(s);gate(chosen);text=templ.format(s);ids=list(map(int,core.encode_text(text)));cue=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float);x=interact(cue,address(truth[s]['key']),.75)
            a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);salt=(TRAIN+HELD).index(templ) if arm=='sham' else None
            drive=None if arm=='off' else [selected(truth[chosen]['key'],i,salt) for i in range(2)]
            start0=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));rows=[observed_tick(a,drive,full=True,feedback=arm!='static') for _ in range(8)]
            first=next((i for i,r in enumerate(rows) if r['current_events']>0),None)
            assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start0[0]+8,start0[1]+8)
            return dict(source=s,address_source=chosen,pins=truth[s]['pins'],proof=truth[s]['proof'],address_pins=truth[chosen]['pins'],cue=text,ids=ids,cue_input=pack(cue),input=pack(x),drive=drive,rows=rows,first=first)
        training=[exposure(s,t) for s in subjects for t in TRAIN];state=snap();held=[]
        for s in subjects:
            for t in HELD:
                restore_state(state);held.append(exposure(s,t))
        restore_state(state);swap=[]
        if arm=='address':
            for i,s in enumerate(subjects):
                for t in HELD:
                    restore_state(state);swap.append(exposure(s,t,subjects[(i+1)%len(subjects)]))
            restore_state(state)
        result['arms'][arm]=dict(training=training,read=held,swap=swap,owner=state[1],previous=state[4]);save()
        print(seed,arm,'training',sum(r['first'] is not None for r in training),'read',sum(r['first'] is not None for r in held),flush=True)
    restore();return dict(**result,physical_ticks=1168,calibration_ticks=16,rollback_exact=True,no_native_training=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);checkpoint=a.out.with_suffix('.partial.json')
    try:c=native(core,a.seed,torch,checkpoint)
    finally:core.close()
    out=dict(scope='source-neutral continuous comparator feedback; no native knowledge writes',assets=ASSETS,torch=torch.__version__,capture=c)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(a.out)
    if checkpoint.exists():checkpoint.unlink()
if __name__=='__main__':main()
