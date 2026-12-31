import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_alias_common_hkb_p140.native import CONTEXT
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Memory,Observation,point
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.example import vertex
from ..hkb.superposition import values,basis
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ..blue_distributed_tangent.gram_sham import compile_sham,interact
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.app.data import TokenizedDialogPair

SEEDS=(11867,);ARMS=('content','status','constant');LABELS=('red','blue','green');ABSTAIN='unknown'
def run(core,seed,arm,torch,preflight=False,checkpoint=None):
    from ziwago.cognition.language import query_preparation as qp
    obj=torch.load(checkpoint,map_location='cpu',weights_only=False);assert obj['seed']==seed;core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==obj['pin'];del obj
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=True;loop.mesh_synapse_updates_enabled=True;core.online_learning_enabled=False;core.external_online_learning_allowed=False
    G,L,D,S,M,J,A=fixture(core);N=Memory()
    for i,b in enumerate(('Mila','Hector')):
        _,v,s,sh=capture(core,'Talia',b,'met','.');x,y=s[0];N=N.write(Observation(sh,f'identity-{i}','predicate',tuple(point(t) for t in v[x:y]),'actor'),expected_digest=N.digest)
    model=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,model.pin)
    senses=tuple(sorted({x[3] for x in ALIASES}));registry=Registry('sense-coords','semantic-rel',(CONTEXT,),senses);sch=registry.digest();ids=['actor']+[f'target-{s}-{ctx}' for s in senses for ctx in SCOPES];owner=ExperienceCore(KnowledgeBody('source-sense',ids,{registry.family:('agent','patient')}),'source-sense',scope='plain')
    fitkeys=[(s,ctx) for s in senses[:4] for ctx in SCOPES];heldkeys=[(s,ctx) for s in senses[4:6] for ctx in SCOPES];affected=set(heldkeys[:3]);negative=[(s,ctx) for s in senses[6:] for ctx in SCOPES];negative_fit=negative[:4];negative_held=negative[4:];assert len(negative_fit)==4 and len(negative_held)==2
    def cls_index(s,ctx,offset=0):return (senses.index(s)+tuple(SCOPES).index(ctx)+offset)%3
    def fact(s,ctx,g,rev=0,offset=0):
        return event('fact-'+s+'-'+ctx,'group-'+s+'-'+ctx+'-'+str(g),'actor',registry.family,'target-'+s+'-'+ctx,partition='fit',revision=rev,scope=ctx,context=registry.coordinate(CONTEXT,s,expected_schema=sch),time=0,after={'trend':vertex(cls_index(s,ctx,offset))},after_levels={'trend':12})
    owner.revise(tuple(fact(s,ctx,g) for s,ctx in fitkeys+heldkeys for g in (0,1)),expected_digest=owner.digest())
    def compile_reader():return Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch)
    reader=compile_reader();source={};train=[];held=[];neg=[];source_raw_fit=[];native_phase0=qp.prepare_ordered_residual_input
    for group,keys in [('fit',fitkeys),('held',heldkeys),('negative_fit',negative_fit),('negative_held',negative_held)]:
        for s,ctx in keys:
            alias,canon,d,_,_=next(r for r in ALIASES if r[3]==s)
            for i in ((0,1) if group in ('fit','negative_fit') else (2,3)):
                x,y=('Talia','Witness') if i%2==0 else ('Witness','Talia');mid=(canon,'was '+canon+' by',alias,'was '+alias+' by')[i];c=capture(core,x,y,mid,DOMAINS[d][i%2]+SCOPES[ctx]);text,v,sp,sh=c;key=tuple(core.encode_text(text));assert key not in source;source[key]=(s,ctx,c,group)
                if group=='fit':
                    train.append((text,LABELS[cls_index(s,ctx)]));native=core.compute_stimulus_vec64(list(key));raw,_=native_phase0(core,text,native,token_ids=list(key));source_raw_fit.append(raw.detach().float().cpu().contiguous().numpy().reshape(64))
                elif group=='held':held.append((text,LABELS[cls_index(s,ctx)]))
                elif group=='negative_fit':train.append((text,ABSTAIN))
                else:neg.append((text,ABSTAIN))
    assert len(train)==32 and len(held)==12 and len(neg)==4 and len(core.encode_text(ABSTAIN))==1 and all(len(core.encode_text(t))==1 for p,t in train+held+list(OLD)+list(OLD_HELD))
    rot,rank,dim=compile_sham(np.asarray(source_raw_fit),seed+75071);R=np.random.default_rng(seed+7741).normal(size=(256,64));phase_calls=[];stage='train';cls=type(core);prep0=cls._prepare_language_query
    def read(q):
        s,ctx,c,group=q;_,v,sp,sh=c;rec=ContextReceipt.from_observation(ctx,sh,v,sp);loc=LocationReceipt.from_observation(ctx,CONTEXT,0,sh,v,sp);out=reader.read(owner,registry,G,L,D,S,J,model,N,v,sp,rec,loc,expected_source=sh,expected_pins=pins,expected_names=N.digest);assert not out.execution_permitted
        if out.status!='observed_in_scope':assert out.field is None;return out.status,None
        m=reader.m256;status,f=m.recover(out.key);assert status=='recovered' and np.allclose(values(f),np.asarray(out.field),atol=1e-8,rtol=0);slot=next(s for p in m.pages for s in p.slots if s.key==out.key)
        if arm=='bound':C=slot.columns(256,m.seed)
        else:
            cols=[j for i in slot.indices() for j in (3*i,3*i+1,3*i+2,192+i)];C=basis(256)[:,cols]
        v0=C@values(f);return out.status,v0@R
    source_checks={};class_vectors={};fit_car=[];fit_sham=[]
    for key,q in source.items():
        st,z=read(q);wanted='unknown' if q[3].startswith('negative') else 'observed_in_scope';assert st==wanted,(q[0],q[1],st,wanted);source_checks[st]=source_checks.get(st,0)+1
        if z is not None and arm!='bound':
            c=cls_index(q[0],q[1]);
            if c in class_vectors:assert np.array_equal(z,class_vectors[c])
            else:class_vectors[c]=z.copy()
        if q[3]=='fit':
            native=core.compute_stimulus_vec64(list(key));u,_=native_phase0(core,q[2][0],native,token_ids=list(key));x=u.detach().float().cpu().contiguous().numpy().reshape(64).astype(float);fit_car.append(interact(x,z,.6));fit_sham.append(interact(x,rot@z,.6))
    a,b=np.asarray(fit_car),np.asarray(fit_sham);gram_error=float(np.max(abs(a@a.T-b@b.T)));assert gram_error<1e-8
    # Independent status axis orthogonal to the observed numeric content span;
    # no answer vocabulary IDs enter the direction construction.
    cv=np.stack([class_vectors[i] for i in sorted(class_vectors)]);_,sv,vh=np.linalg.svd(cv,full_matrices=False);rk=int(np.sum(sv>sv[0]*1e-10));basis0=vh[:rk];u=np.random.default_rng(seed+8089).normal(size=64);u=u-basis0.T@(basis0@u);u=u/np.linalg.norm(u);assert np.max(np.abs(cv@u))<1e-8
    if preflight:return dict(seed=seed,arm=arm,source_checks=source_checks,gram_error=gram_error,physical_ticks=0,preflight=True)
    def raw(self,prompt,native,**kw):
        x,report=native_phase0(self,prompt,native,**kw)
        if self is not core:return x,report
        ids0=tuple(self.encode_text(prompt))
        if ids0 not in source:return x,report
        q=source[ids0];v=q[2][1];actual=np.stack([self.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids0]);assert np.array_equal(v,actual)
        status,z=read(q);sh=q[2][3]
        arr=x.detach().float().cpu().contiguous().numpy().reshape(64).astype(float);new=interact(arr,z,.6) if z is not None else arr.copy()
        if arm in ('status','constant'):
            sign=1. if arm=='constant' or status=='observed_in_scope' else -1.;new=interact(new,sign*u,.35)
        assert np.isclose(np.linalg.norm(new),np.linalg.norm(arr),atol=1e-8)
        phase_calls.append((stage,sh,status,sha256(new.astype('<f4').tobytes()).hexdigest()));report=dict(report);report['ordered_input']=new.copy();return torch.as_tensor(new,dtype=native.dtype,device=native.device),report
    def prep(self,prompt,q,*args,**kw):
        if self is core:kw['query_preparation_mode']='consistent' if tuple(self.encode_text(prompt)) in source else 'native'
        return prep0(self,prompt,q,*args,**kw)
    qp.prepare_ordered_residual_input=raw;cls._prepare_language_query=prep
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    ticks=evalticks=0;waves=[];evals=[]
    def evaluate(rows):
        nonlocal evalticks
        pin=digest();out=[];cache=ExternalEvaluationBackupCache();ctx0=cls.evaluation_context
        def rngpin():
            n=np.random.get_state();return sha256(torch.random.get_rng_state().numpy().tobytes()+n[1].tobytes()+repr((n[0],n[2:],random.getstate())).encode()).hexdigest()
        rp=rngpin()
        def restore():
            assert digest()==pin and rngpin()==rp
        def ctx(self,*args,**kwargs):
            if self is core:
                assert not kwargs.get('external_backup_cache');kwargs['external_backup_cache']=cache;kwargs['strict_content']=True
            return ctx0(self,*args,**kwargs)
        cls.evaluation_context=ctx
        dist0=cls._language_token_distribution;trace=[];trace_phase='none';labelids=[int(core.encode_text(t)[0]) for t in LABELS]+[int(core.eos_token_id),int(core.encode_text(ABSTAIN)[0])]
        def capture_readout(self,q,prefix,pos,*args,**kwargs):
            result=dist0(self,q,prefix,pos,*args,**kwargs)
            if self is core:
                ids,logits,_,_=result;live=bool(self.spiking_language_loop.last_spike_nonzero);item=dict(phase=trace_phase,pos=int(pos),prefix=list(map(int,prefix)),event=live,candidate_count=len(ids))
                if live:
                    ids0=list(map(int,ids));assert len(ids0)==len(logits)==50257
                    ix=[ids0.index(t) for t in labelids]
                    item.update(top=int(ids0[int(logits.argmax())]),scores=[float(logits[j]) for j in ix],ranks=[1+int((logits>logits[j]).sum()) for j in ix])
                trace.append(item)
            return result
        cls._language_token_distribution=capture_readout
        try:
            for prompt,target in rows:
                restore();tt={};tticks=0;trace.clear()
                if target is not None:
                    trace_phase='teacher';T=core.teacher_forced_likelihood(prompt,target,native_trace_diagnostics=True);tt=T['token_rank_trace'][0] if T.get('available') else {};tticks=T.get('measured_physical_ticks',0);restore()
                trace_phase='free';start=int(core.chemistry.tick)
                with core.evaluation_context():
                    f=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False,query_preparation_mode='consistent');nt=int(core.chemistry.tick)-start
                ids0=f.get('selected_surface_token_ids',[]);want=core.encode_text(target) if target is not None else None;eos=bool(f.get('stopped_by_learned_eos'));out.append(dict(source=sha256(prompt.encode()).hexdigest(),target=want,teacher_event=tt.get('mesh_event_available'),teacher_rank=tt.get('target_rank_in_evaluated_distribution'),candidate_count=tt.get('candidate_count'),teacher_ticks=tticks,free_ticks=nt,ids=ids0,eos=eos,correct=ids0==want and eos if want is not None else None,finish=f.get('generation_finish_reason'),readout=list(trace)));evalticks+=tticks+nt
        finally:cls._language_token_distribution=dist0;cls.evaluation_context=ctx0;cache.close()
        restore();return out
    def scores(groups):return {k:sum(r['correct'] is True for r in v) for k,v in groups.items()}
    try:
        baseline_old=dict(old=evaluate(OLD),oldheld=evaluate(OLD_HELD));assert scores(baseline_old)=={'old':4,'oldheld':2}
        for i in range(5,11):
            rr=train;pairs=[TokenizedDialogPair('p255-'+('old' if i<=4 else 'new')+'-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rr)];start=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus',query_preparation_mode='consistent');n=int(core.chemistry.tick)-start;ticks+=n;waves.append(dict(wave=i,ticks=n,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')));print(seed,arm,i,waves[-1],len(phase_calls),flush=True)
            if i in (7,10):
                groups=dict(old=evaluate(OLD),oldheld=evaluate(OLD_HELD))
                if i>4:groups.update(fit=evaluate(train),held=evaluate(held),negative_held=evaluate(neg))
                evals.append(dict(wave=i,groups=groups,scores=scores(groups)));print(seed,arm,i,evals[-1]['scores'],flush=True)
        pin=digest();stage='before';base_eval=evaluate(held);negative=evaluate(neg);assert digest()==pin
        def stage_rows(offset):return [(p,LABELS[cls_index(source[tuple(core.encode_text(p))][0],source[tuple(core.encode_text(p))][1],offset if tuple(source[tuple(core.encode_text(p))][:2]) in affected else 0)]) for p,_ in held]
        owner.revise(tuple(fact(s,ctx,0,1,1) for s,ctx in sorted(affected)),expected_digest=owner.digest());reader=compile_reader();stage='conflict';conflict=evaluate([(p,ABSTAIN) for p,_ in held if tuple(source[tuple(core.encode_text(p))][:2]) in affected]);assert digest()==pin
        owner.revise(tuple(fact(s,ctx,1,1,1) for s,ctx in sorted(affected)),expected_digest=owner.digest());reader=compile_reader();stage='revised';revision=evaluate(stage_rows(1));assert digest()==pin
        owner.revise(tuple(fact(s,ctx,g,2,0) for s,ctx in sorted(affected) for g in (0,1)),expected_digest=owner.digest());reader=compile_reader();stage='reversal';rev=evaluate(held);assert digest()==pin
        assert base_eval==rev
        aff=[i for i,(p,t) in enumerate(held) if tuple(source[tuple(core.encode_text(p))][:2]) in affected];prot=[i for i in range(len(held)) if i not in aff];assert all(base_eval[i]==revision[i] for i in prot)
        if False:assert all((a['ids'],a['eos'],a['finish'])==(b['ids'],b['eos'],b['finish']) for a,b in zip(base_eval,revision))
        flip=sum(base_eval[i]['correct'] and revision[i]['correct'] and base_eval[i]['ids']!=revision[i]['ids'] for i in aff)
        lid=[core.encode_text(t)[0] for t in LABELS]
        def free_onset(row):return next((r for r in row['readout'] if r['phase']=='free' and r['pos']==0),None)
        ordering=[]
        for i in aff:
            a,b,c=map(free_onset,(base_eval[i],revision[i],rev[i]));oldi=lid.index(base_eval[i]['target'][0]);newi=lid.index(revision[i]['target'][0])
            rec=dict(i=i,old_index=oldi,new_index=newi,both_event=bool(a and b and a['event'] and b['event']))
            if rec['both_event']:
                rec.update(before_margin=a['scores'][oldi]-a['scores'][newi],revision_margin=b['scores'][newi]-b['scores'][oldi],reversal_margin=c['scores'][oldi]-c['scores'][newi],before_over_eos=a['scores'][oldi]-a['scores'][3],revision_over_eos=b['scores'][newi]-b['scores'][3],reversal_over_eos=c['scores'][oldi]-c['scores'][3])
            ordering.append(rec)
        def fate(row):
            a=free_onset(row)
            if a is None or not a['event']:return 'eventless_onset'
            if row['eos'] and not row['ids']:return 'premature_eos'
            if row['target'] is None:return 'unknown_emission' if row['ids'] else 'unknown_no_content'
            if row['ids']!=row['target']:return 'wrong_fact'
            if row['eos']:return 'exact_naturally_terminated'
            return 'correct_content_no_eos'
        from collections import Counter
        fate_counts={k:dict(Counter(fate(row) for row in rows)) for k,rows in [('before',base_eval),('revision',revision),('reversal',rev),('conflict',conflict),('unknown',negative)]}
    finally:qp.prepare_ordered_residual_input=native_phase0;cls._prepare_language_query=prep0
    known_distinct=len({tuple(r['target']) for r in base_eval if r['correct'] is True});negative_correct=sum(r['correct'] is True for r in negative);conflict_correct=sum(r['correct'] is True for r in conflict);negative_wrong_fact=sum(any(i in lid for i in r['ids']) for r in negative);conflict_wrong_fact=sum(any(i in lid for i in r['ids']) for r in conflict);last=evals[-1]['scores'];gate=last['old']==4 and last['oldheld']==2 and last['held']>=6 and known_distinct>=2 and flip>=4 and negative_correct>=3 and conflict_correct>=4 and negative_wrong_fact==0 and conflict_wrong_fact==0
    return dict(seed=seed,arm=arm,gate=gate,known_distinct=known_distinct,baseline_old=scores(baseline_old),negative_correct=negative_correct,conflict_correct=conflict_correct,negative_wrong_fact=negative_wrong_fact,conflict_wrong_fact=conflict_wrong_fact,status_axis_pin=sha256(u.astype('<f8').tobytes()).hexdigest(),training_ticks=ticks,evaluation_ticks=evalticks,waves=waves,evaluations=evals,source_checks=source_checks,gram_error=gram_error,source_calls=len(phase_calls),source_receipts=sha256(repr(phase_calls).encode()).hexdigest(),stage_status={s:{k:sum(a[0]==s and a[2]==k for a in phase_calls) for k in set(a[2] for a in phase_calls if a[0]==s)} for s in set(a[0] for a in phase_calls)},before=base_eval,revision=revision,reversal=rev,affected=aff,protected=prot,flip=flip,conflict=conflict,negative=negative,affected_ordering=ordering,fate_counts=fate_counts,readout_label_ids=lid+[int(core.eos_token_id),int(core.encode_text(ABSTAIN)[0])])
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',required=True,choices=ARMS);p.add_argument('--preflight',action='store_true');p.add_argument('--local-checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    import ziwago
    assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,a.arm,torch,a.preflight,a.local_checkpoint);a.out.write_text(json.dumps(dict(scope='P288_epistemic_source_native',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
