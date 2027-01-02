"""NKB-4 native independent Y575 owners; self-derived phase margins.

No HELD or expected token enters anchor construction. The old chartered
receiver is only a positive qualification/retention control. During all
lessons lexical mixing is off. All arms use the same genuine factual packet
and native loss. No new durable memory, external solver, or W edits.
"""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575 import run as y575
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import read,arr
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from experiments.knowledge_core_unification.nkb3_unified.causal_native import teaching_scope,changes,tensors
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
from experiments.knowledge_core_unification.nkb3_unified.cold_plasticity import PacketTransport
from ziwago.app.data import TokenizedDialogPair
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout
from ziwago.cognition.language.phase_credit import observe_self,self_anchors,EndogenousMargins,phase_plasticity,MODES



def fixed_projection(core,rows):
    """HELD evaluation-only W localization at already observed coordinates.

    Never consulted by any writer, guard, anchor admission or control choice.
    Original self-selected winner is the comparator, not a teacher target.
    """
    loop=core.spiking_language_loop;out=[]
    with torch.no_grad():
        for r in rows:
            if not r['native_eventful']:continue
            x=torch.from_numpy(arr(r['x'])).to(loop.w_projector);scores=x@loop.w_projector
            col=loop.token_to_col[int(r['winner'])];own=float(scores[col]);pred=int(scores.argmax());scores[col]=-torch.inf
            out.append(dict(position=r['position'],same_winner=pred==col,margin=own-float(scores.max())))
    return out


def run(seed,assets,checkpoint,prior,out,prior_gate=None):
    assert not out.exists()
    d=dict(seed=seed,status='running',scope='source-only native phase credit and self-margin preservation',physical_ticks=0,arms={},calibration=[])
    def save():
        t=out.with_suffix('.partial');t.write_text(json.dumps(d,allow_nan=False,separators=(',',':')));t.replace(out)
    save();old=json.loads(prior.read_text());assert old['seed']==seed and old['held']['C']['all_complete']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False) # own local trusted runtime
    body,m,states,sources,fits,held=y575.fixture(seed);core,lex,chart=y575.make_core(seed,assets,m,sources)
    try:
        core.load_runtime_state(saved['runtime'],remove_missing_attributes=True)
        torch.random.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        assert state_hash(core)==saved['owner_sha'] and rng_pin()==saved['rng_sha'] and clocks(core)==tuple(saved['clock'])
        assert y575.data_sha256(core.spiking_language_loop.w_projector)==saved['projector_sha']
        oldpole=next(r['stock_pole'] for r in old['transport'] if r['address'][5]==sources[0]['id'])
        m2,c2,_=y575.extend(core,lex,body,m,chart,states,sources,arr(oldpole));assert c2.map_sha==old['extension']['after_chart_sha']
        assert state_hash(core)==saved['owner_sha'] and rng_pin()==saved['rng_sha']
        session=dict(memory=m2,chart=c2,reserved=[s['id'] for s in sources]);receipts=[]
        layout=Layout();hs={};proofs={}
        for name in session['reserved']:hs[name],proofs[name]=carrier(m2,y575.key(name),layout)
        assert proofs==saved['source_proofs'];d['cold_exact']=True;save()
        stock_poles=type(core).compute_clause_attractor_poles
        # Positive qualification with the original chart, never an HKB claim.
        if prior_gate is None:
            with y575.route(core,lex,session,receipts):baseline=read(core,held)
            used=baseline['report']['physical_ticks']
        else:
            # Reuse a previous actual live gate only on this exact cold owner;
            # this is NOT a new physical read and never counted as one.
            pg=json.loads(prior_gate.read_text());assert pg['seed']==seed and pg['cold_exact'] and pg['qualification']['completed']
            baseline=pg['qualification']['raw'];assert baseline['owner_sha']==saved['owner_sha'] and baseline['rollback_exact']
            used=0
        _,ok,q=y575.witnesses(core,baseline,held);d['physical_ticks']+=used
        d['qualification']=dict(completed=ok,ticks=used,previous_live_ticks=baseline['report']['physical_ticks'] if prior_gate else 0,cases=q,raw=baseline);save()
        if not ok:d['status']='qualification_refused';save();return
        parent=state_hash(core);rp=rng_pin();clock=clocks(core)
        assert parent==saved['owner_sha'] and rp==saved['rng_sha']
        snap=core.export_runtime_state();reference={k:v.detach().clone() for k,v in tensors(core).items()};rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
        bank=NativeKnowledgeCore(core.moe_cortex.n_columns,layout,capacity=2);bank_pin=bank.fingerprint();adapter=PacketTransport(core,bank)
        def exact(label):
            actual=state_hash(core);rr=rng_pin();cc=clocks(core)
            if actual!=parent or rr!=rp or cc!=clock:
                current=core.export_runtime_state(reuse_tensors=True,versions={});bad=[]
                for key in current:
                    if y575.data_sha256(current[key])!=y575.data_sha256(snap[key]):
                        if isinstance(current[key],dict) and isinstance(snap[key],dict):
                            bad.extend(f'{key}.{k}' for k in current[key].keys()|snap[key].keys() if k not in current[key] or k not in snap[key] or y575.data_sha256(current[key][k])!=y575.data_sha256(snap[key][k]))
                        else:bad.append(key)
                d.setdefault('preflight_refusals',[]).append(dict(stage=label,runtime_fields=bad,rng_identical=rr==rp,clock_identical=cc==clock));save()
                raise AssertionError('exact parent mismatch at '+label+' '+str(bad))
        exact('prepared snapshot and bank')
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True);torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
            assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock and bank.fingerprint()==bank_pin
        expected_ids={}
        def evaluation_outcome(c,r):
            # Pure post-read evaluation, never warm the owner's BPE cache.
            rows=[v for v in r['rows'] if v['id']==c['id']]
            q=qualified(rows,expected_ids[c['id']],eos=core.eos_token_id);native=r['report']['rows'][0]
            return [dict(id=c['id'],prefix=q['observed_prefix'],native_eos=native['learned_eos'],complete=bool(q['completed'] and native['completed_correct'] and native['learned_eos']))]
        def measure(cases,typed,*,chart_on=False,observe=False):
            rows=[];total=0;anchors=[];chart_n=len(receipts)
            if chart_on and (typed or observe):raise ValueError('chart is retention only')
            for c in cases:
                with y575.route(core,lex,session,receipts):
                    if chart_on:r=read(core,[c]);windows=[]
                    else:
                        # Preserve the original native literal admission, remove
                        # ONLY the external carrier. No legacy witness routes.
                        with scoped(type(core),'compute_clause_attractor_poles',stock_poles):
                            if typed:
                                if observe:
                                    with observe_self(core) as observed,teaching_scope(adapter,hs[c['source']],'genuine') as windows:
                                        exact('live self observation before read')
                                        r=read(core,[c])
                                    exact('live self observation after read')
                                    actual=r['report']['rows'][0]['raw_decisions']
                                    if [x['physical_observation']['frame_ticks'] for x in actual]!=[list(o.ticks) for o in observed]:raise ValueError('self observation clock mismatch')
                                    aa=self_anchors(core,observed,windows,[x['selected'] for x in actual]);anchors.extend(aa)
                                    d['calibration'].append(dict(case=c['id'],anchors=len(aa),phases=[a.phase for a in aa],margins=[a.margin for a in aa],role_masses=[list(a.role_mass) for a in aa]))
                                else:
                                    with teaching_scope(adapter,hs[c['source']],'genuine') as windows:r=read(core,[c])
                            else:r=read(core,[c]);windows=[]
                total+=r['report']['physical_ticks'];rows.append(dict(case=c['id'],result=r,outcome=evaluation_outcome(c,r),windows=windows))
            if not chart_on:assert len(receipts)==chart_n
            d['physical_ticks']+=total
            return dict(ticks=total,rows=rows),anchors
        # Disjoint FIT1 calibration, FIT0 rehearsal, and predeclared HELD0
        # evaluation; no selection by current outputs or expected answers.
        calibrate=[next(c for c in fits if c['source']==k and c['id'].endswith('fit1')) for k in hs]
        teach=[next(c for c in fits if c['source']==k and c['id'].endswith('fit0')) for k in hs]
        held_eval=[next(c for c in held if c['source']==k and c['id'].endswith('test0')) for k in hs]
        assert not {c['id'] for c in calibrate}&{c['id'] for c in teach+held_eval}
        source0=next(iter(hs));novel=dict(id='novel-context',source=source0,phase='new',train=f'Record the backup label of source {source0}.',test=f'Report the backup label of source {source0}.',answer='silver velvet')
        assert len(core.encode_text(novel['answer']))==2 and not set(core.encode_text(novel['answer']))&set(core.encode_text(novel['test']))
        assert novel['answer'] not in {c['answer'] for c in fits};teach.append(novel)
        for c in calibrate+teach+held_eval:expected_ids[c['id']]=tuple(core.encode_text(c['answer']))
        # BPE cache belongs to the serialized runtime. Explicitly roll back
        # all validation tokenization instead of excluding cache from a pin.
        current=core.export_runtime_state(reuse_tensors=True,versions={})
        changed=[k for k in current if y575.data_sha256(current[k])!=y575.data_sha256(snap[k])]
        assert set(changed)<={'bpe_cache'} and rng_pin()==rp and clocks(core)==clock
        d['tokenizer_preflight_rollback']=dict(changed_only_cache=bool(changed));del current
        restore();exact('tokenizer validation exact rollback')
        d['calibration_read'],anchors=measure(calibrate,True,observe=True);d['anchor_count']=len(anchors);save()
        if not anchors or not {'onset','continuation','closure'}<={a.phase for a in anchors}:
            d['status']='self_anchor_refused';save();return
        exact('calibration finished');guard=EndogenousMargins(core,anchors);exact('guard construction');d['anchor_rank']=guard.basis.shape[1];d['anchor_bytes']=sum(a.coordinate.numel()*a.coordinate.element_size() for a in guard.anchors)+guard.basis.numel()*guard.basis.element_size()+guard.X.numel()*guard.X.element_size();save()
        d['before_old_stock'],_=measure(held_eval,False);d['before_old_typed'],_=measure(held_eval,True);d['before_novel_typed'],_=measure([novel],True);save()
        exact('all baselines finished')
        for mode in MODES:
            restore();a=dict(training=[],parent=parent,clock=clock,bank=bank_pin);d['arms'][mode]=a;save()
            for i,c in enumerate(teach):
                begin=clocks(core);start=time.perf_counter();norm_targets=None
                if mode=='scalar_control':
                    norm_targets={r['position']:r['update']['requested_norm'] for r in d['arms']['phase_guard']['training'][i]['credit'] if r['update'] is not None}
                with phase_plasticity(core,guard,mode,norm_targets=norm_targets) as credit,teaching_scope(adapter,hs[c['source']],'genuine') as windows:
                    stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('nkb4-native-phase',core.encode_text(c['train']),core.encode_text(c['answer']))],wave_idx=i+3,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
                used=clocks(core)[0]-begin[0];assert used==clocks(core)[1]-begin[1]>0 and bank.fingerprint()==bank_pin and not bank.pages
                assert all(not w['acquired'] and not w['resonances'] and all(x['record']=='source_only' for x in w['deliveries']) for w in windows)
                assert sum(r['native_updated'] for r in credit)==int(stats.get('spiking_token_updates',0))
                d['physical_ticks']+=used;a['training'].append(dict(lesson=i,kind='novel' if i==2 else 'rehearsal',ticks=used,elapsed=time.perf_counter()-start,updates=int(stats.get('spiking_token_updates',0)),windows=windows,credit=credit));save()
            a['synaptic_changes']=changes(core,reference);pin=state_hash(core);rpin=rng_pin();cc=clocks(core)
            a['fixed_old_typed']=fixed_projection(core,[r for v in d['before_old_typed']['rows'] for r in v['result']['rows']])
            a['fixed_old_chart']=fixed_projection(core,[r for r in baseline['rows'] if r['id'] in {v['id'] for v in held_eval}])
            a['old_typed'],_=measure(held_eval,True);save()
            a['old_chart'],_=measure(held_eval,False,chart_on=True);save()
            a['novel_stock'],_=measure([novel],False);a['novel_typed'],_=measure([novel],True);save()
            assert state_hash(core)==pin and rng_pin()==rpin and clocks(core)==cc and bank.fingerprint()==bank_pin
            a['read_rollback_exact']=True;save()
        restore();d['parent_restored']=True;d['bank_unchanged']=bank.fingerprint()==bank_pin and not bank.pages;d['status']='complete';save()
    except BaseException as ex:
        d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()
    print(seed,d['status'],d['physical_ticks'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(28461,28463),required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--prior-gate',type=Path);a=p.parse_args();run(a.seed,a.assets,a.checkpoint,a.prior,a.out,a.prior_gate)
