import argparse,json,random,functools
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T,test_rows as reference_test_rows
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ..purple_vsa2_native_trial_journal_p257.journal import Journal,identity
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
SEEDS=(10649,11831,11839,11863,11867,11887,11897)
ARMS=('paired','normmatch')
from ..purple_vsa2_margin_budget_p193.solver import Budget
from ..purple_vsa2_global_margin_credit_p250.solver import Solver
from ..purple_vsa2_dual_margin_p282.solver import MixedSolver
STATES2=(("warm","dry","red"),("warm","wet","blue"),("cold","dry","green"),("cold","wet","yellow"))
TRAIN2=("The material is {} and {}. Give its assigned label.","Sample status: {} temperature and {} moisture. State the assigned label.")
HELD2=("Which code belongs to a {} sample that is {}?","Classify the material: moisture is {}; temperature is {}.")
def run(core,seed,torch,checkpoint,journal_path=None,one_arm=False):
    import ziwago.cortex.spiking_language as mod
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
    core.online_learning_enabled=False;core.external_online_learning_allowed=False
    train=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label) for a,b,label in STATES2]+[(HELD2[1].format(b,a),label) for a,b,label in STATES2]
    def wave(rows,idx,stage):
        # Same P155 ID convention and explicit wave index.
        pairs=[TokenizedDialogPair(('p155-' if stage=='old' else 'p251-')+stage+'-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)]
        t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=idx,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-t
        return dict(ticks=ticks,**{k:r.get(k) for k in ('spiking_token_updates','spiking_eventless_tokens','spiking_zonal_spike_count','spiking_mesh_winner_count','spiking_readout_update_norm_sum','spiking_readout_applied_delta_norm_sum','hippocampal_episodes_trained')})
    def ev_ticks(groups):return sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for q in groups.values() for r in q)
    oldwaves=[];oldeval=[]
    if checkpoint is not None:
        obj=torch.load(checkpoint,map_location='cpu',weights_only=False);assert obj['seed']==seed
        core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==obj['pin'];del obj
    else:
        assert seed==10649
        for i in range(1,17):
            oldwaves.append(wave(OLD,i,'old'))
            if i in (2,4,8):
                v=dict(old=test_rows(core,OLD,torch),held=test_rows(core,OLD_HELD,torch));oldeval.append(v);print(seed,'old',i,sum(q['free_correct'] for q in v['old']),flush=True)
    # Capture actual old train and held teacher source features.
    cls=type(core);teacher0=cls.teacher_forced_likelihood;dist0=cls._language_token_distribution;active=False;features=[];active_index=-1
    def teacher(self,prompt,reference,**kwargs):
        nonlocal active,active_index
        if self is not core:return teacher0(self,prompt,reference,**kwargs)
        assert not active;active=True;active_index+=1
        try:return teacher0(self,prompt,reference,**kwargs)
        finally:active=False
    def dist(self,q,prefix,pos,*args,**kwargs):
        result=dist0(self,q,prefix,pos,*args,**kwargs)
        if self is core and active:
            ids,logits,out,l5=result;assert len(ids)==len(logits)==50257
            if int(pos)==0 and bool(self.last_token_evidence_trace[-1].get('mesh_event_available',False)):
                x=loop.decoder_input(loop.last_features).detach().float().cpu().contiguous().reshape(-1).clone();assert bool(torch.isfinite(x).all());features.append((active_index,x))
        return result
    cls.teacher_forced_likelihood=teacher;cls._language_token_distribution=dist
    try:
        old=test_rows(core,OLD,torch);oldh=test_rows(core,OLD_HELD,torch)
    finally:cls.teacher_forced_likelihood=teacher0;cls._language_token_distribution=dist0
    if checkpoint is not None:
        saved=Path(f"/tmp/p249-{seed}.json");assert saved.exists();prior=json.loads(saved.read_text())["seeds"][str(seed)]["evaluations"][-1]["groups"];old_receipt_equal=(old==prior["old"] and oldh==prior["held"])
    oldeval.append(dict(old=old,held=oldh));qual=sum(r['free_correct'] for r in old)==4 and sum(r['free_correct'] for r in oldh)==2
    print(seed,'old16',sum(r['free_correct'] for r in old),sum(r['free_correct'] for r in oldh),len(features),flush=True)
    result=dict(seed=seed,old_receipt_equal=old_receipt_equal if checkpoint is not None else None,old_waves=oldwaves,old_milestones=oldeval,old_qualified=qual,old_training_ticks=sum(x['ticks'] for x in oldwaves),old_evaluation_ticks=sum(ev_ticks(v) for v in oldeval),arms={})
    if not qual:return result
    old_all=old+oldh;old_pairs=OLD+OLD_HELD;selected=[(i,x) for i,x in features if i<4 and old_all[i]['free_correct']]
    assert len(selected)==4;X=torch.stack([x for i,x in selected]);targets=[loop.token_to_col[int(core.encode_text(old_pairs[i][1])[0])] for i,x in selected];eos=loop.token_to_col[int(core.eos_token_id)];solver=Budget(X,targets,eos,loop.w_projector.shape[1]);glob=Solver(X,targets,loop.w_projector.shape[1])
    base=core.export_runtime_state();pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();base_raw=(X@loop.w_projector.detach()).clone()
    result['basis']=dict(features=len(selected),dimension=X.shape[1],sha256=sha256(X.numpy().astype('<f4').tobytes()).hexdigest(),target_count=len(set(targets)));result['initial_global_margins']=glob.margins(base_raw).tolist()
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
    journal=Journal(journal_path,dict(identity(__file__,seed,pin,tr,nr,rr,['purple_vsa2_native_acquisition_p132', 'purple_vsa2_margin_budget_p193', 'purple_vsa2_margin_credit_p176', 'purple_vsa2_global_margin_credit_p250','purple_vsa2_dual_margin_p282','purple_vsa2_native_trial_journal_p257']),runtime='9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280'),ARMS) if journal_path is not None else None
    for arm in ARMS:
        if journal is not None and journal.has(arm):
            result["arms"][arm]=journal.get(arm);print(seed,arm,"resume verified completed arm",flush=True);continue
        restore();orig=mod._update_projector;records=[];glob=Solver(X,targets,loop.w_projector.shape[1]);refreshes=[];refresh_ticks=0
        lcls=type(loop);comp0=cls._language_token_components;learn0=lcls.learn;pending=None;previous=None;current=None;enabled=False;seq=0
        def qhash(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        @functools.wraps(comp0)
        def comp(self,q,prefix,pos,*args,**kw):
            nonlocal pending,previous,seq
            r=comp0(self,q,prefix,pos,*args,**kw)
            if self is core and enabled:
                seq+=1
                if int(pos)==0:previous=None
                out=r[1];frames=tuple(out.zone_event_frames);pending=dict(seq=seq,q=qhash(q),pos=int(pos),prefix=list(map(int,prefix)),ticks=[int(f.tick_id) for f in frames],out=out)
            return r
        @functools.wraps(learn0)
        def learn(self,out,target,*args,**kw):
            nonlocal current,pending
            if self is not loop or not enabled:return learn0(self,out,target,*args,**kw)
            assert pending is not None and pending['out'] is out;current={**pending,'target':int(target)}
            try:return learn0(self,out,target,*args,**kw)
            finally:current=None;pending=None
        def update(weights,features,error,gain,**kwargs):
            nonlocal previous
            assert current is not None
            paired=False;earlier=previous;pair_before=None;pair_index=None;pair_eos=None;pair_feature=None
            if current['pos']==0 and current['target']!=int(core.eos_token_id):previous=dict(seq=current['seq'],q=current['q'],target=current['target'],ticks=current['ticks'],feature=features.detach().clone())
            active_solver=glob
            if current['pos']==1 and current['target']==int(core.eos_token_id) and earlier is not None and earlier['seq']+1==current['seq'] and earlier['q']==current['q'] and current['prefix']==[earlier['target']] and earlier['ticks'] and current['ticks'] and current['ticks'][0]>earlier['ticks'][-1]:
                paired=True;pair_index=loop.token_to_col[earlier['target']];pair_eos=loop.token_to_col[int(core.eos_token_id)];pair_feature=earlier['feature'];pair_before=float(pair_feature.to(weights)@(weights[:,pair_index]-weights[:,pair_eos]));active_solver=MixedSolver(torch.cat((X,pair_feature.unsqueeze(0)),dim=0),list(targets)+[pair_index],loop.w_projector.shape[1],paired={len(X):pair_eos});previous=None
            assert kwargs.get('optimizer','sgd')=='sgd' and kwargs.get('weight_decay',0.)==0.
            before=active_solver.margins(active_solver.score_panel(weights));old_eos=solver.margins(weights).clone();feasible=True;ratio=1.;corrections=0;selected_count=0;residual=None
            if arm=='stock':raw,applied=orig(weights,features,error,gain,**kwargs)
            elif arm=='eos':
                lam,ratio,feasible,_,_=solver.project_budget(features,error,gain,torch.zeros_like(old_eos));corrections=int((lam>0).sum());selected_count=len(lam)
                if not feasible:raw,applied=orig(weights,features,error,0.,**kwargs)
                else:
                    raw,applied=orig(weights,features,error,gain,**kwargs)
                    for i,v in enumerate(lam):
                        if float(v)>0:
                            r,ap=orig(weights,solver.X[i].to(features),solver.D[i].to(error),float(v),**kwargs);raw+=r;applied+=ap
            else:
                plan=active_solver.project(weights,features,error,gain);ratio=plan.ratio;feasible=plan.feasible;selected_count=len(plan.pairs);corrections=sum(v>0 for v in plan.coefficients);residual=plan.residual
                if arm=='normmatch':raw,applied=orig(weights,features,error,gain*ratio,**kwargs)
                elif not feasible:raw,applied=orig(weights,features,error,0.,**kwargs)
                elif not corrections:raw,applied=orig(weights,features,error,gain,**kwargs)
                else:raw,applied=active_solver.apply(weights,features,error,gain,plan)
            after=active_solver.margins(active_solver.score_panel(weights));actual=float((after-before).min());eos_delta=float((solver.margins(weights)-old_eos).min())
            if arm=='paired':
                assert actual>=-3e-5,(actual,residual)
                if paired:assert float(pair_feature.to(weights)@(weights[:,pair_index]-weights[:,pair_eos]))-pair_before>=-3e-5
            if arm=='eos':assert eos_delta>=-3e-5
            records.append(dict(ratio=ratio,raw=raw,applied=applied,feasible=feasible,min_theory=residual,min_actual=actual,min_eos=eos_delta,corrections=corrections,active=selected_count,position=current['pos'],pair_eligible=paired,pair_margin_delta=(float(pair_feature.to(weights)@(weights[:,pair_index]-weights[:,pair_eos]))-pair_before if paired else None),earlier_ticks=earlier['ticks'] if paired else None,current_ticks=current['ticks'] if paired else None))
            return raw,applied
        mod._update_projector=update;cls._language_token_components=comp;lcls.learn=learn;waves=[];evaluations=[]
        try:
            for i in range(1,13):
                previous=None;pending=None;enabled=True;waves.append(wave(train,16+i,'new'));enabled=False
                if i in (3,6,9):
                    # Observe only the actual old training sources, never old held.
                    features.clear();active_index=-1;cls.teacher_forced_likelihood=teacher;cls._language_token_distribution=dist
                    try:observed=test_rows(core,OLD,torch)
                    finally:cls.teacher_forced_likelihood=teacher0;cls._language_token_distribution=dist0
                    refresh_ticks+=ev_ticks({'old':observed});vectors=[x.clone() for x in X];labels=list(targets);admitted=0
                    for j,v in features:
                        if j>=4 or float(v.norm())<=1e-12:continue
                        t=loop.token_to_col[int(core.encode_text(OLD[j][1])[0])]
                        if any(t==ht and torch.equal(v,z) for z,ht in zip(vectors,labels)):continue
                        vectors.append(v);labels.append(t);admitted+=1
                    # Preserve static train-only old basis; refresh is matched read-only exposure.
                    refreshes.append(dict(wave=i,observed_events=len(features),admitted=admitted,basis_rows=len(glob.X),free_correct=sum(r['free_correct'] for r in observed),observed_sha=[sha256(v.numpy().astype('<f4').tobytes()).hexdigest() for _,v in features]));print(seed,arm,'refresh',refreshes[-1],flush=True)
                if i in (3,6,12):
                    # Projection diagnostic computed before any restored evaluation.
                    delta=X@loop.w_projector.detach()-base_raw;g=dict(new=test_rows(core,train,torch),held=test_rows(core,held,torch),old=test_rows(core,OLD,torch),old_held=test_rows(core,OLD_HELD,torch));scores={k:sum(r['free_correct'] for r in v) for k,v in g.items()};evaluations.append(dict(waves=i,groups=g,scores=scores,max_protected_logit_drift=float(delta.abs().max()),rms_protected_logit_drift=float(delta.square().mean().sqrt())));print(seed,arm,i,scores,evaluations[-1]['max_protected_logit_drift'],flush=True)
        finally:enabled=False;mod._update_projector=orig;cls._language_token_components=comp0;lcls.learn=learn0
        assert len(records)==sum(w['spiking_token_updates'] or 0 for w in waves)
        last=evaluations[-1];scores=last['scores'];shared=sorted(set(tuple(r['target']) for r in last['groups']['new'] if r['free_correct'])&set(tuple(r['target']) for r in last['groups']['held'] if r['free_correct']));result['arms'][arm]=dict(waves=waves,evaluations=evaluations,training_ticks=sum(w['ticks'] for w in waves),evaluation_ticks=sum(ev_ticks(v['groups']) for v in evaluations)+refresh_ticks,refresh_ticks=refresh_ticks,refreshes=refreshes,pair_eligible=sum(r["pair_eligible"] for r in records),pair_margin_min=min((r["pair_margin_delta"] for r in records if r["pair_eligible"]),default=None),credit_events=len(records),median_residual=float(np.median([r['ratio'] for r in records])) if records else None,update_norm=sum(r['applied'] for r in records),margin_min=min((r['min_actual'] for r in records),default=None),infeasible=sum(not r['feasible'] for r in records),corrections=sum(r['corrections'] for r in records),shared_correct_identities=shared,gate=scores['old']==4 and scores['old_held']==2 and scores['new']>=6 and scores['held']>=6 and len(shared)>=3,records=records,max_active=max((r['active'] for r in records),default=0))
        if journal is not None:journal.save(arm,result["arms"][arm])
        if one_arm and len(result["arms"])<len(ARMS):
            restore();return None
    restore();result['old_pin']=pin;return result
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--local-checkpoint',type=Path);p.add_argument('--one-arm',action='store_true');p.add_argument('--candidate-root',type=Path,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    import ziwago
    assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        r=run(core,a.seed,torch,a.local_checkpoint,a.out.with_suffix(".journal.json"),a.one_arm)
        if r is not None:a.out.write_text(json.dumps(dict(scope='P283_dual_margin_native',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
