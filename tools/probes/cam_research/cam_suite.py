"""Bounded reproducible CPU portfolio linking all CAM-Dynamics reference modules.

Every row is synthetic; it checks mathematical mechanisms and their controls,
not native language, physiological calibration, or deployment eligibility.
"""
from __future__ import annotations

from dataclasses import asdict
import numpy as np

from . import cam_retrieval as retrieval, cam_credit as credit, cam_context as context
from . import cam_compression as compression, cam_response as response, cam_replay as replay


def run_reference_suite(seed=20261227):
    if type(seed) is not int or not 0<=seed<=2**63-2:raise ValueError('Provide a bounded integer seed')
    rng=np.random.default_rng(seed)
    results={}
    # D1: independent dev/test seeds, fixed read time chosen only on dev.
    def cohort(first):
        rows=[];labels=[]
        for k in range(first,first+4):
            r=np.random.default_rng(seed+k);p=r.choice([-1.,1.],(10,48));w=p.T@p/48;np.fill_diagonal(w,0)
            q=p.copy()
            for i in range(len(q)):q[i,r.choice(48,9,replace=False)]*=-1
            t=retrieval.ca3_trajectory(q,w,np.zeros_like(w),np.zeros_like(w),8)
            rows.extend(np.moveaxis(t,0,1));labels.extend(p)
        return np.asarray(rows),np.asarray(labels)
    x,y=cohort(0);v,z=cohort(4)
    window=retrieval.fit_read_window(x,y,target_encoding='bipolar')
    chosen=np.stack([retrieval.read_at_window(row,window) for row in v])
    acc=lambda a:float(np.mean(np.where(a>0,1.,-1.)==z))
    results['D1']={'read_window':asdict(window),'dev_cases':len(x),'test_cases':len(v),
        'heldout_cue_bits':acc(v[:,0]),'heldout_fixed_bits':acc(chosen),'heldout_final_bits':acc(v[:,-1]),
        'capacity_frontier':retrieval.capacity_frontier(width=32,loads=(4,8,16),seeds=(seed,seed+1,seed+2))}
    # D2: matched rate dynamics; preserve cue-only and static-mask controls.
    n=48;p=rng.choice([-1.,1.],(19,n));target=p[0];j=1.5*p.T@p/np.sqrt(19*n);m=rng.normal(size=(n,n))/np.sqrt(n)
    cue=1.25*target+rng.normal(size=n);z0=rng.normal(size=n)
    results['D2']={}
    for mode in ('cue_only','constant','finite','hard','static_hard'):
        t=retrieval.gated_retrieval(cue,j,m,z0,steps=128,mode=mode)
        results['D2'][mode]={'final_overlap':float(np.mean(target*np.tanh(t.states[-1]))),
                            'final_bit_accuracy':float(np.mean(np.sign(t.states[-1])==target))}
    # D3: exact decomposition and fixed skew controls.
    w=np.array([[.4,.7],[-.2,.3]])
    parts=retrieval.symmetry_diagnostic(w)
    results['D3']={'reconstruction_error':float(np.max(np.abs(w-parts['symmetric']-parts['skew']))),
                  'zero_skew_candidate':retrieval.sequence_variant(w,0.).tolist(),
                  'quadratic_skew':float(np.array([1.,2.])@parts['skew']@np.array([1.,2.]))}
    # D4: independent finite difference exposes short-term state pathway.
    pre=np.array([[.4],[.2],[.6]]);dp=np.array([[1.],[0.],[0.]])
    fd=credit.audit_stp_finite_difference(pre,np.array([[.8]]),np.array([[.8]]),np.ones((1,1),bool),dp)
    results['D4']={'finite_difference_max_abs_error':fd.max_absolute_error,
                   'valid_positions':int(fd.valid.sum()),'state_path_last':float(fd.state_term[-1,0]),
                   'direct_path_last':float(fd.direct_only[-1,0])}
    # D5: true independent directions require more than a scalar feedback basis.
    a=rng.normal(size=(32,2));teacher=a@np.array([[1.,-1.],[1.,1.]])
    families=['fit']*16+['dev']*16
    results['D5']={str(rank):{'heldout_rmse':credit.fit_vector_feedback(a,teacher,families,train_families=('fit',),dev_families=('dev',),rank=rank).heldout_rmse} for rank in (1,2)}
    # D6: conservative fast->slow transfer on eligible detached contacts.
    slow=np.array([[.25,.25]],np.float32);fast=np.array([[.5,-.25]],np.float32);mask=np.ones_like(slow,bool)
    proposal=credit.propose_conservative_consolidation(slow,fast,mask,np.array([[False,True]]),mask,
                                                      fraction=.5,slow_bounds=(-1.,1.),fast_bounds=(-1.,1.))
    results['D6']={'effective_sum_equal':proposal.effective_sum_equal,'applied':proposal.applied.tolist(),
                   'execution_permitted':proposal.execution_permitted,
                   'continual_metrics':asdict(credit.continual_learning_metrics([1.,0.],[.98,0.],[.1,.6]))}
    # D7: shared context gating + provenance group mass and exact bitemporal answers.
    mix=context.mix_pre_mesh_cues([1.,0.],None,[context.CueSource('episodic',[0.,1.],.4,('same',)),context.CueSource('tdr',[0.,1.],.4,('same',))])
    key=context.FactKey('entity','property','demo')
    ledger=context.VersionLedger((context.FactVersion('old',key,'A',1,0,None,'source'),
                  context.FactVersion('new',key,'B',5,4,None,'source',('old',))))
    results['D7']={'grouped_cue':mix.cue.tolist(),'groups':mix.groups,
        'context_weights':context.context_modular_weights(np.ones((2,2)),[1.,0.]).tolist(),
        'history':asdict(ledger.query(key,valid_at=2,known_at=6)),
        'current':asdict(ledger.query(key,valid_at=5,known_at=6)),
        'future_acquisition_excluded':asdict(ledger.query(key,valid_at=5,known_at=3))}
    # D8: stable address and held-out content alignment.
    pairs=[context.AddressPair(str(i),str(i),'fit',old,old[::-1]) for i,old in enumerate(([1.,0.],[0.,1.],[-1.,0.],[0.,-1.]))]
    alignment=context.fit_stable_address_alignment(pairs)
    results['D8']=asdict(context.evaluate_alignment(alignment,[context.AddressPair('held','held','dev',[.3,.7],[.7,.3])]))
    # D9: equal-rank task-aware compression vs variance, dev rank selection.
    def split(name):
        y=np.tile([-1.,1.],128);rng.shuffle(y)
        x=np.stack([rng.normal(0,10 if name=='train' else 20,len(y)),.3*y+rng.normal(0,.15,len(y))],axis=1)
        return compression.OfflineSplit(name,x,y[:,None],tuple(f'{name}:{i//8}' for i in range(len(y))),outcome='classification')
    tr,de=split('train'),split('dev')
    results['D9']={k:asdict(compression.evaluate_compression(compression.fit_compression(tr,1,method=k,seed=seed),de)) for k in ('pca','predictive','random')}
    select=compression.select_rank(tr,de,(1,2),max_task_mse=1.,min_accuracy=.8)
    results['D9']['selected_dev_rank']=select.selected.rank if select.selected else None
    # D10 + D11: common LTI reference with nonnormal transient response.
    A=np.array([[.9,2.],[0.,.9]]);B=C=np.eye(2)
    g=context.linear_cross_lag_responses(A,B,C,{'one':[1.,0.],'two':[0.,1.]},(0,1,3))
    results['D10']={'labels':g.labels,'status':g.status,'gram':g.cosine.tolist()}
    atlas=response.finite_time_lti(A,B,C,horizon=32)
    results['D11']={k:atlas[k] for k in ('spectral_radius','peak_initial_state_gain','peak_initial_state_gain_tick','controllability','observability')}
    # D12: exact known chronological edges, limited abstract cost and shadow-only E/I.
    episodes=[replay.ReplayEpisode(str(i),'train',replay.Chronology('a'*64,'line',i,10+i,None if i==0 else 9+i),1.,
                gain=1.,need=1.,score_split='dev',score_source_sha256='b'*64,score_family_id='dev',rare=i==0) for i in range(4)]
    results['D12']={'plan':replay.plan_replay(episodes,budget=4.,now_tick=20,seed=seed,transition_cost=.1),
        'shadow_ei':replay.shadow_ei_credit([.1],[.05],[1.],[1.],observed=[True],protected=[False]),
        'shadow_budget':replay.allocate_shadow_plasticity([.2,.1],[1.,None],energy=.5,forecast=.2,protected=[False,False])}
    return {'schema':'ziwago.cam_reference_suite.v1','seed':seed,'status':'SYNTHETIC_REFERENCE_ONLY',
            'mechanisms':results,'release_permitted':False,'assimilation_claimed':False,'native_ticks':0}
