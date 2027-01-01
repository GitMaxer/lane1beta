"""Native causal learning: acquired typed HKB vs no injection vs geometric sham.

One frozen parent and the same teacher lesson, no Y575 lexical carrier or
legacy witness on the training path. Actual Flat plasticity only. The HKB
source facts were acquired from a separate neutral observation, not from
the new response target. No extra physical ticks or direct decoder editing.
"""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
from contextlib import contextmanager
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import read
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import named_vector
from experiments.knowledge_core_unification.nkb2_coordinate.native_smoke import LESSONS
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_role_resonance import RoleWindow

SEEDS=(28461,28463)
CASES=(
 dict(id='new-a',phase='A',train='Record the signal of north marker.',test='Report the signal of north marker.',answer='silver amber'),
 dict(id='new-b',phase='B',train='Record the signal of south marker.',test='Report the signal of south marker.',answer='silver marble'),
)
MODES=('genuine','observe','geometry_sham')
OLD_CASES=tuple(dict(id=f'old-{i}',phase='old',train=prompt,test=prompt,answer=answer) for i,(prompt,answer,_) in enumerate(LESSONS))


def rotated_lane(lane,layout):
    """Fixed role-local orthogonal permutation, preserving all role norms/Grams."""
    i=ROLES.index(lane.kind);sl=layout.slices[i]
    v=lane.values.copy();v[sl]=np.roll(v[sl],max(1,layout.roles[i]//3))
    if np.array_equal(v,lane.values):raise ValueError('degenerate geometry control')
    # Explicit non-authoritative identity; never a direct acquired page dose.
    return port.Lane('sham:'+lane.record,lane.kind,lane.index,v,lane.weight)


@contextmanager
def teaching_scope(adapter,lease,mode,dose_targets=None):
    if mode not in MODES:raise ValueError('unknown learning arm')
    if (mode=='geometry_sham')!=(dose_targets is not None):raise ValueError('explicit matched-dose targets only for sham')
    with adapter.open(lease,mode='observe' if mode=='observe' else 'CB',budget=2,max_gain=.1,record_dendrites=False) as receipt:
        orig=port.Window
        def factory(session,q,position):
            w=orig(session,q,position)
            if isinstance(w,RoleWindow) and session.owner is adapter.owner and session.core is adapter.bank:
                if mode=='geometry_sham':
                    w.by_zone={z:tuple(rotated_lane(l,adapter.bank.layout) for l in group) for z,group in w.by_zone.items()}
                    finish=w.finish
                    def finish_control(out):
                        finish(out);r=session.windows[-1]
                        r['geometry_control']='role_local_permutation'
                        r['physical_authority_verified']=False
                    w.finish=finish_control
                afferent=w.afferent
                def measured(z,x,tick):
                    n=len(w.delivered);y=afferent(z,x,tick)
                    if len(w.delivered)==n:return y
                    r=w.delivered[-1];cap=r['dose'];r['native_cap']=cap
                    if mode=='geometry_sham':
                        k=(int(position),int(tick),int(z),r['kind'])
                        # Equalize downward to the genuine requested dose only.
                        # Metabolic feasibility remains authoritative.
                        target=dose_targets.get(k,0.);applied=min(target,cap)
                        if applied<cap:
                            if applied==0:y=x
                            else:
                                group=w.by_zone[z];lane=group[(tick-w.start-1+5*w.position+3*z)%len(group)]
                                from ziwago.memory.native_knowledge_core import unit
                                direction=torch.as_tensor(np.array(unit(lane.values),copy=True),device=x.device,dtype=x.dtype).reshape_as(x)
                                y=x+direction*applied
                            r['dose']=applied;r['afferent']=port._hash_tensor(y)
                        r['dose_target']=target;r['dose_shortfall']=max(0.,target-applied)
                    r['actual_delta_norm']=float((y.double()-x.double()).norm())
                    return y
                w.afferent=measured
            return w
        try:
            port.Window=factory;yield receipt
        finally:port.Window=orig


def tensors(core):
    out={'sll.projector':core.spiking_language_loop.w_projector}
    for z,col in enumerate(core.moe_cortex.columns):
        for name in ('w_ff','w_fb','w_rec'):
            syn=getattr(col,name)
            for attr in ('w_slow','w_fast'):
                value=getattr(syn,attr,None)
                if isinstance(value,torch.Tensor):out[f'z{z}.{name}.{attr}']=value
        for name in ('w_syn','w_apical_gate','w_branch_cascade'):
            value=getattr(col.dendrite,name,None)
            if isinstance(value,torch.Tensor):out[f'z{z}.dendrite.{name}']=value
    return out


def changes(core,reference):
    result={}
    for name,value in tensors(core).items():
        old=reference[name];v=value.detach();assert v.shape==old.shape and v.dtype==old.dtype
        # Chunk exact represented delta; no giant FP64 matrix duplication.
        sq=0.;n=0
        for a,b in zip(v.flatten().split(1_000_000),old.flatten().split(1_000_000)):
            d=a.double()-b.double();sq+=float(d.square().sum());n+=int(torch.count_nonzero(d))
        result[name]=dict(changed=n,l2=sq**.5,sha=data_sha256(v),before_sha=data_sha256(old))
    return result


def outcome(core,cases,result):
    rr=[]
    for c in cases:
        rows=[r for r in result['rows'] if r['id']==c['id']]
        q=qualified(rows,tuple(core.encode_text(c['answer'])),eos=core.eos_token_id)
        native=next(r for r in result['report']['rows'] if r['case_id']==c['id'])
        rr.append(dict(id=c['id'],prefix=q['observed_prefix'],native_eos=native['learned_eos'],
                       complete=bool(q['completed'] and native['completed_correct'] and native['learned_eos'])))
    return rr


def dose_comparison(a,b):
    # Compare identical actual tick/zone/role slots. Do not force a dose
    # through metabolism to obtain matching; report mismatches explicitly.
    def rows(arm):
        return {(l['lesson'],w['position'],x['tick'],x['zone'],x['kind']):x
                for l in arm['training'] for w in l['windows'] for x in w['deliveries'] if x['dose']>0}
    x,y=rows(a),rows(b);common=x.keys()&y.keys()
    return dict(genuine=len(x),sham=len(y),common=len(common),
                equal_base=sum(x[k]['base']==y[k]['base'] for k in common),
                requested_dose_matched=sum(abs(x[k]['dose']-y[k]['dose'])<=1e-7*max(1.,x[k]['dose']) for k in common),
                actual_dose_matched=sum(abs(x[k]['actual_delta_norm']-y[k]['actual_delta_norm'])<=1e-7*max(1.,x[k]['actual_delta_norm']) for k in common),
                genuine_actual_total=sum(v['actual_delta_norm'] for v in x.values()),sham_actual_total=sum(v['actual_delta_norm'] for v in y.values()),
                metabolic_shortfall=sum(v.get('dose_shortfall',0.) for v in y.values()),
                geometry_distinct=sum(x[k]['geometry']!=y[k]['geometry'] for k in common),
                genuine_total=sum(v['dose'] for v in x.values()),sham_total=sum(v['dose'] for v in y.values()))


def run(seed,assets,out):
    assert not out.exists();torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
    d=dict(seed=seed,status='running',scope='causal native training without external lexical carrier',observation=[],arms={},physical_ticks=0)
    def save():
        t=out.with_suffix('.partial');t.write_text(json.dumps(d,allow_nan=False,separators=(',',':')));t.replace(out)
    save();core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False)
        toks=[core.encode_text(c['answer']) for c in CASES]
        assert len(toks[0])==len(toks[1])==2 and toks[0][0]==toks[1][0] and toks[0][1]!=toks[1][1]
        assert all(not set(core.encode_text(c['answer']))&set(core.encode_text(c[k])) for c in CASES for k in ('train','test'))
        bank=NativeKnowledgeCore(2,Layout(),capacity=2);v=CoordinateView(core,bank)
        # Genuine pre-observation of facts; same independent acquisition
        # fixture as RACR, response prefix 'silver' is never taught here.
        for i,(prompt,answer,source) in enumerate(LESSONS):
            h=HarmonicCode.from_fields(bank.layout,[named_vector([r,label],n) for r,label,n in zip(ROLES,source,bank.layout.roles)])
            begin=clocks(core)
            with core.native_knowledge_session(bank,h,mode='observe',budget=2) as session:
                stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('nkb3-observation',core.encode_text(prompt),core.encode_text(answer))],wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
            updates=int(stats.get('spiking_token_updates',0))
            status=session.learn_observed(f'fact-{i}') if updates else 'no_native_update'
            used=clocks(core)[0]-begin[0];assert used==clocks(core)[1]-begin[1]>0
            d['physical_ticks']+=used;d['observation'].append(dict(status=status,ticks=used,updates=updates,windows=session.windows));save()
        if len(bank.pages)!=2:d['status']='acquisition_refused';save();return
        adapter=NKB2GeometryPort(core,bank,v)
        leases=[v.compose(*(v.address(f'fact-{i}',r) for r in ROLES)) for i in range(2)]
        bank_pin=bank.fingerprint();parent=state_hash(core);rp=rng_pin();clock=clocks(core)
        # Actual parent physiology, but no additional physical time. The
        # causal learning arms retain fixed full budgets for comparability.
        chem=core.chemistry
        energy=np.clip((chem.zone_atp*(1-chem.zone_ado)).detach().cpu().numpy(),0,1)
        rec=[]
        for z in range(bank.zones):
            x=getattr(core.moe_cortex,'_last_col_spikes',{}).get(z)
            rec.append(float((x!=0).float().mean()) if x is not None and x.numel() else 0.)
        ch=tuple(float(np.clip(getattr(chem.s,k,0.)/2.,0,1)) for k in ('ach','ne','da','ht'))
        d['preflight']=[]
        for l in leases:
            choice=adapter.adapt(l,energy,rec,ch,dict(object=1.,relation=1.,context=1.),max_budget=2)
            interactions=adapter.interaction(l,choice.activation)
            d['preflight'].append(dict(budget=choice.budget,covered=choice.covered_mass,requested=choice.requested_mass,
                                      unresolved=choice.unresolved,planning_calls=choice.planning_calls,interaction_calls=len(interactions)))
        assert bank.fingerprint()==bank_pin and state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock
        save()
        snap=core.export_runtime_state();reference={k:x.detach().clone() for k,x in tensors(core).items()}
        rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True)
            torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
            assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock and bank.fingerprint()==bank_pin
        def measure(typed,cases=CASES):
            rows=[];total=0
            for i,c in enumerate(cases):
                if typed:
                    with adapter.open(leases[i],budget=2,max_gain=.1,record_dendrites=False) as receipt:
                        r=read(core,[c])
                    w=receipt
                else:r=read(core,[c]);w=[]
                total+=r['report']['physical_ticks'];rows.append(dict(case=c['id'],result=r,outcome=outcome(core,[c],r),windows=w))
            d['physical_ticks']+=total;return dict(ticks=total,rows=rows)
        d['before_stock']=measure(False);d['before_typed']=measure(True);d['before_old']=measure(False,OLD_CASES);save()
        assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock
        for mode in MODES:
            restore();a=dict(training=[],parent=parent,clock=clock,bank=bank_pin)
            d['arms'][mode]=a;save()
            for i,c in enumerate(CASES):
                start=clocks(core);t=time.perf_counter()
                targets=None
                if mode=='geometry_sham':
                    g=d['arms']['genuine']['training'][i]
                    targets={(w['position'],x['tick'],x['zone'],x['kind']):x['dose'] for w in g['windows'] for x in w['deliveries']}
                with teaching_scope(adapter,leases[i],mode,targets) as receipt:
                    stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('nkb3-causal-learning',core.encode_text(c['train']),core.encode_text(c['answer']))],wave_idx=i+3,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
                used=clocks(core)[0]-start[0];assert used==clocks(core)[1]-start[1]>0 and bank.fingerprint()==bank_pin
                for w in receipt:
                    planned={(x['record'],x['role'],x['zone']):x['geometry'] for x in w['resonances']}
                    for x in w['deliveries']:
                        record=x['record'].removeprefix('sham:') if mode=='geometry_sham' else x['record']
                        key=(record,x['kind'],x['zone']);assert key in planned
                        if mode=='geometry_sham':
                            assert x['record'].startswith('sham:') and x['geometry']!=planned[key] and x['dose']<=x['native_cap']
                        else:assert x['geometry']==planned[key]
                        if x['dose']>0:assert x['actual_delta_norm']>0
                        if mode=='observe':assert x['dose']==0 and x['actual_delta_norm']==0
                d['physical_ticks']+=used;a['training'].append(dict(lesson=i,ticks=used,elapsed=time.perf_counter()-t,updates=int(stats.get('spiking_token_updates',0)),windows=receipt));save()
            a['synaptic_changes']=changes(core,reference)
            learned=state_hash(core);rr=rng_pin();cc=clocks(core)
            a['free_stock']=measure(False);a['free_typed']=measure(True);a['old_retention']=measure(False,OLD_CASES)
            assert state_hash(core)==learned and rng_pin()==rr and clocks(core)==cc and bank.fingerprint()==bank_pin
            a['read_rollback_exact']=True;save()
        d['dose_match']=dose_comparison(d['arms']['genuine'],d['arms']['geometry_sham'])
        restore();d['parent_restored']=True;d['bank_unchanged']=bank.fingerprint()==bank_pin;d['status']='complete';save()
    except BaseException as ex:
        d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()
    print(seed,d['status'],d['physical_ticks'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
