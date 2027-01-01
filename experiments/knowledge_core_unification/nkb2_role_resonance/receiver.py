"""Role-addressed source-only native receiver; no lexical-chart carrier.

Y575 qualification remains untouched. Fixed FIT observations are used only
to estimate local phase sensitivity. The held assessment freezes every owner
state; no generated target, decoder label or held row informs the GOA.
"""
import argparse,json,random,time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575 import run as y575
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import read
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier, gram_sham
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, HarmonicCode, Layout, ROLES
from ziwago.memory.native_role_resonance import role_session, PhaseGOA

SEEDS=(28461,28463)
MODES=('observe','CB','role_CB','swap_role','flat_role','gram_role','phase_role')


def contrasts(a,b,h,k):
    """Match only same causal prefix, base afferent, role, clock and physical dose."""
    scores=[]; details=[]
    pa={x['position']:x['selected'] for x in a['result']['rows']}
    pb={x['position']:x['selected'] for x in b['result']['rows']}
    bw={w['position']:w for w in b['windows']}
    for w in a['windows']:
        pos=w['position'];v=bw.get(pos)
        if v is None or w['ca3']!=v['ca3'] or w['start']!=v['start'] or any(i not in pa or i not in pb or pa[i]!=pb[i] for i in range(pos)):continue
        bm={(r['tick'],r['zone']):r for r in v['deliveries']}
        ad={(r['tick'],r['zone']):r for r in w['dendritic']}
        bd={(r['tick'],r['zone']):r for r in v['dendritic']}
        af={r['tick']:r for r in w['frames']};bf={r['tick']:r for r in v['frames']}
        for r in w['deliveries']:
            key=(r['tick'],r['zone']);q=bm.get(key)
            if q is None or key not in ad or key not in bd:continue
            if (r['base']!=q['base'] or r['kind']!=q['kind'] or r['kind'] not in ROLES
                or r['dose']<=1e-10 or abs(r['dose']-q['dose'])>1e-7*max(1.,r['dose'])):continue
            l=ROLES.index(r['kind']);distance=float(np.linalg.norm(h.fields[l]-k.fields[l]))
            x,y=ad[key],bd[key]
            delta=np.asarray(x['branches'],dtype=np.float64)-np.asarray(y['branches'],dtype=np.float64)
            if delta.shape[-1]!=7:raise ValueError('not seven native branches')
            d=np.linalg.norm(delta.reshape(-1,7),axis=0)
            soma=float(np.linalg.norm(np.asarray(x['vs'])-np.asarray(y['vs'])))
            bv=np.linalg.norm((np.asarray(x['branch_v'])-np.asarray(y['branch_v'])).reshape(-1,7),axis=0)
            tick=r['tick'];f1=af.get(tick);f2=bf.get(tick)
            scores.append((pos,r['kind'],r['dose'],float(np.linalg.norm(d)),distance))
            details.append(dict(position=pos,role=r['kind'],zone=r['zone'],dose=r['dose'],source_contrast=distance,
                                afferent_distinct=r['afferent']!=q['afferent'],branches=d.tolist(),branch_voltage=bv.tolist(),soma=soma,
                                spikes_distinct=x['spikes']!=y['spikes'],
                                mesh_distinct=f1['mesh']!=f2['mesh'] if f1 and f2 else None,
                                mesh_source_distinct=f1['final_source']!=f2['final_source'] if f1 and f2 else None))
    return scores,details


def run(seed,assets,directory,checkpoint=None,prior=None,prior_weights=None,prior_receiver=None):
    target=directory/f'{seed}-receiver.json';assert not target.exists()
    d=dict(seed=seed,status='waiting_qualification',planned_modes=list(MODES),attempts=[],fit_attempts=[],physical_ticks=0)
    def save():
        tmp=target.with_suffix('.partial');tmp.write_text(json.dumps(d,allow_nan=False,separators=(',',':')));tmp.replace(target)
    save();live={};orig_route=y575.route;orig_count=y575.counted_observe

    @contextmanager
    def route(core,lex,session,receipts):
        live.update(session=session,receipts=receipts,stock_poles=type(core).compute_clause_attractor_poles)
        with orig_route(core,lex,session,receipts):yield

    def count(core,cases,fit,receipts,ledger):
        baseline=orig_count(core,cases,fit,receipts,ledger)
        if ledger['name']!='held_C':return baseline
        d['requalification_ticks']=ledger['ticks'];save()
        _,ok,stats=y575.witnesses(core,baseline,cases)
        d['qualification']=dict(completed=ok,cases=stats,owner=state_hash(core),rng=rng_pin(),clock=clocks(core))
        if not ok:d['status']='positive_receiver_refused';save();return baseline
        d['status']='qualified_native_receiver';save()
        session=live['session'];layout=Layout();keys=[y575.key(c) for c in session['reserved']]
        hs={};proofs={}
        for k in keys:hs[k[5]],proofs[k[5]]=carrier(session['memory'],k,layout)
        assert len(hs)==2 and len({h.fingerprint for h in hs.values()})==2
        if 'checkpoint_proofs' in live:assert proofs==live['checkpoint_proofs']
        d['sources']=proofs;shams={k:gram_sham(h) for k,h in hs.items()}
        d['gram_residual']=max(abs(float(a@b)-float(c@e)) for a,b,c,e in zip(*[h.fields for h in hs.values()],*[h.fields for h in shams.values()]))
        bank=NativeKnowledgeCore(core.moe_cortex.n_columns,layout,capacity=2)
        before=bank.fingerprint();parent=state_hash(core);rp=rng_pin();clock=clocks(core);W=y575.data_sha256(core.spiking_language_loop.w_projector)
        d['bank_initial']=before;d['projector']=W
        chart_len=len(live['receipts'])
        phase=None

        def attempt(case,mode,is_fit):
            other=next(k for k in hs if k!=case['source'])
            h=hs[other] if mode=='swap_role' else shams[case['source']] if mode=='gram_role' else hs[case['source']]
            if mode in ('object_swap','relation_swap'):
                i=('object_swap','relation_swap').index(mode);fields=list(h.fields);fields[i]=hs[other].fields[i]
                h=HarmonicCode(layout,tuple(fields))
            assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock
            actual=0;orig_tick=core.life.tick
            def tick(*a,**kw):
                nonlocal actual
                a0=clocks(core)
                try:return orig_tick(*a,**kw)
                finally:
                    end=clocks(core);assert end[0]-a0[0]==end[1]-a0[1]>=0;actual+=end[0]-a0[0]
            start=time.perf_counter();cpu_start=time.process_time();row=dict(case_id=case['id'],mode=mode,source=h.fingerprint,parent=parent,rng=rp,clock=clock,projector=W)
            try:
                # Restore only chart mixing; the original native CA3 and the
                # literal/native generation guard continue to execute.
                cm=(core.native_knowledge_session(bank,h,mode=mode,budget=2,max_gain=.1)
                    if mode in ('observe','CB') else role_session(core,bank,source=h,budget=2,max_gain=.1,
                        phase=phase if mode=='phase_role' else None,sham='flat' if mode=='flat_role' else None,
                        activation_source=hs[case['source']]))
                with scoped(type(core),'compute_clause_attractor_poles',live['stock_poles']),scoped(core.life,'tick',tick),cm as port:
                    result=read(core,[case],fit=is_fit)
                assert actual==result['report']['physical_ticks'] and len(live['receipts'])==chart_len
                windows=port.windows if mode in ('observe','CB') else port
                row.update(result=result,windows=windows,chart_receipt_delta=0)
                # FIT uses only actual physical outputs; no witness-based fit.
                if not is_fit:
                    _,success,st=y575.witnesses(core,result,[case]);row.update(completed=success,sequence=st)
                assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock and bank.fingerprint()==before and y575.data_sha256(core.spiking_language_loop.w_projector)==W
                row['rollback_exact']=True
            except BaseException as ex:
                row.update(error=type(ex).__name__+': '+str(ex));raise
            finally:
                row.update(ticks=actual,elapsed_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu_start)
                d['physical_ticks']+=actual;d['fit_attempts' if is_fit else 'attempts'].append(row);save()
            return row

        # Fixed FIT first example per source, disjoint IDs from HELD.
        _,_,_,_,fits,_=y575.fixture(seed)
        fit_cases=[next(c for c in fits if c['source']==k) for k in hs]
        assert not {c['id'] for c in fit_cases}&{c['id'] for c in cases}
        samples=[];detail=[]
        for c in fit_cases:
            a=attempt(c,'role_CB',True)
            k=next(k for k in hs if k!=c['source'])
            for i,mode in enumerate(('object_swap','relation_swap')):
                b=attempt(c,mode,True);fields=list(hs[c['source']].fields);fields[i]=hs[k].fields[i]
                ss,dd=contrasts(a,b,hs[c['source']],HarmonicCode(layout,tuple(fields)))
                samples.extend(x for x in ss if x[1]==ROLES[i]);detail.extend(dict(intervention=mode,**x) for x in dd if x['role']==ROLES[i])
        phase=PhaseGOA.fit(samples)
        phase_effect=any(rank!=tuple(r for r in ROLES if r in rank) for _,rank in phase.ranks)
        d['phase_fit']=dict(ranks=phase.ranks,evidence=phase.evidence,matched=detail,actual_schedule_change=phase_effect,scope='FIT native matched samples only');save()
        for c in cases:
            for mode in MODES:
                # Refuse to advertise unqualified phase adaptation as a run.
                if mode=='phase_role' and not phase_effect:continue
                attempt(c,mode,False)
            a,b=[next(r for r in d['attempts'] if r['case_id']==c['id'] and r['mode']==m) for m in ('role_CB','swap_role')]
            _,dd=contrasts(a,b,hs[c['source']],hs[next(k for k in hs if k!=c['source'])])
            d.setdefault('held_contrasts',[]).extend(dict(case_id=c['id'],**r) for r in dd);save()
        d['status']='complete';d['bank_final']=bank.fingerprint();assert before==d['bank_final'] and not bank.pages;save()
        return baseline

    try:
        if prior_weights is not None:
            # Rebuild the actual two native lessons; skip only earlier
            # rollback-exact evaluation probes. Reuse the previously sealed
            # FIT-only C projector, not held-selected parameters.
            from experiments.knowledge_core_unification.yellow.y450.run import arr
            from ziwago.app.data import TokenizedDialogPair
            assert prior is not None and prior_receiver is not None
            old=json.loads(prior.read_text());oldr=json.loads(prior_receiver.read_text())
            assert old['seed']==seed==oldr['seed'] and old['held']['C']['all_complete'] and old['seal']['fit_only']
            body,m,states,sources,fits,held=y575.fixture(seed)
            core,lex,chart=y575.make_core(seed,assets,m,sources)
            try:
                core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False)
                session=dict(memory=m,chart=chart,reserved=[s['id'] for s in sources]);receipts=[]
                def train(s):
                    pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']]
                    start=clocks(core);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1 if s['phase']=='A' else 2,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
                    used=clocks(core)[0]-start[0];assert used==clocks(core)[1]-start[1]
                    d['rebuild_training_ticks']=d.get('rebuild_training_ticks',0)+used;save()
                with route(core,lex,session,receipts):
                    train(sources[0])
                    assert y575.data_sha256(core.spiking_language_loop.w_projector)==old['A_sha']
                    oldpole=next(r['stock_pole'] for r in old['transport'] if r['address'][5]==sources[0]['id'])
                    m2,c2,_=y575.extend(core,lex,body,m,chart,states,sources,arr(oldpole));session.update(memory=m2,chart=c2)
                    assert c2.map_sha==old['extension']['after_chart_sha']
                    train(sources[1])
                    assert y575.data_sha256(core.spiking_language_loop.w_projector)==old['B_sha']
                    weights=torch.load(prior_weights,map_location='cpu',weights_only=True)
                    C=weights[old['seal']['C_sha']];assert y575.data_sha256(C)==old['seal']['C_sha']==oldr['projector']
                    y575.set_projector(core,C);del weights,C
                    q=oldr['qualification'];assert q['completed']
                    assert state_hash(core)==q['owner'] and rng_pin()==q['rng'] and clocks(core)==tuple(q['clock'])
                    live['checkpoint_proofs']=oldr['sources']
                    d['rebuilt_owner']=dict(owner=q['owner'],rng=q['rng'],clock=q['clock'],chart_exact=True,requires_requalification=True);save()
                    ledger=dict(name='held_C',fit=False,requested=len(held),ticks=0,actual_attempts=0,report_complete=False)
                    count(core,held,False,receipts,ledger);d['requalification_ticks']=ledger['ticks'];save()
            finally:core.close()
        elif checkpoint is None:
            with scoped(y575,'route',route),scoped(y575,'counted_observe',count):y575.run(seed,assets,directory)
        else:
            assert prior is not None
            from experiments.knowledge_core_unification.yellow.y450.run import arr
            old=json.loads(prior.read_text());assert old['seed']==seed and old['held']['C']['all_complete']
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False) # own local trusted checkpoint
            body,m,states,sources,fits,held=y575.fixture(seed)
            core,lex,chart=y575.make_core(seed,assets,m,sources)
            try:
                core.load_runtime_state(saved['runtime'],remove_missing_attributes=True)
                torch.random.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
                assert state_hash(core)==saved['owner_sha'] and rng_pin()==saved['rng_sha'] and clocks(core)==tuple(saved['clock'])
                assert y575.data_sha256(core.spiking_language_loop.w_projector)==saved['projector_sha']
                oldpole=next(r['stock_pole'] for r in old['transport'] if r['address'][5]==sources[0]['id'])
                m2,c2,_=y575.extend(core,lex,body,m,chart,states,sources,arr(oldpole))
                assert c2.map_sha==old['extension']['after_chart_sha']
                assert state_hash(core)==saved['owner_sha'] and rng_pin()==saved['rng_sha']
                live['checkpoint_proofs']=saved['source_proofs']
                d['restored_checkpoint']=dict(owner=saved['owner_sha'],rng=saved['rng_sha'],clock=saved['clock'],chart_exact=True,requires_requalification=True);save()
                session=dict(memory=m2,chart=c2,reserved=[s['id'] for s in sources]);receipts=[]
                ledger=dict(name='held_C',fit=False,requested=len(held),ticks=0,actual_attempts=0,report_complete=False)
                with route(core,lex,session,receipts):count(core,held,False,receipts,ledger)
                d['requalification_ticks']=ledger['ticks'];save()
            finally:core.close()
    except BaseException as ex:
        d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:
        if checkpoint is None and prior_weights is None and d['status']=='waiting_qualification':
            result=json.loads((directory/f'{seed}.json').read_text());d.update(status='fit_gate_refused',qualification_status=result['status']);save()
    print(seed,d['status'],d['physical_ticks'],len(d['attempts']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--prior',type=Path);p.add_argument('--prior-weights',type=Path);p.add_argument('--prior-receiver',type=Path);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory,a.checkpoint,a.prior,a.prior_weights,a.prior_receiver)
