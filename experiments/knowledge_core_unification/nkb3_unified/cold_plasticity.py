"""Causal native teacher credit on exact restored positive Y575 C owner.

A separate source-only experiment: authoritative factual packets remain in
Y575 Memory, no durable copy into NKB1. No chart on the training path.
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
from ziwago.app.data import TokenizedDialogPair
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout
from ziwago.memory.native_role_resonance import role_session
from .causal_native import teaching_scope,changes,tensors,outcome,dose_comparison,MODES


class PacketTransport:
    """Source-only transport, not acquired NKB1 page authority."""
    def __init__(self,owner,bank):
        self.owner,self.bank=owner,bank
    def open(self,source,**options):
        return role_session(self.owner,self.bank,source=source,**options)


def run(assets,checkpoint,prior,out):
    assert not out.exists();seed=28463
    d=dict(seed=seed,status='running',scope='source-only native plasticity on restored positive owner',physical_ticks=0,arms={})
    def save():
        t=out.with_suffix('.partial');t.write_text(json.dumps(d,allow_nan=False,separators=(',',':')));t.replace(out)
    save();old=json.loads(prior.read_text());assert old['seed']==seed and old['held']['C']['all_complete']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False) # own local trusted saved runtime
    body,m,states,sources,fits,held=y575.fixture(seed);core,lex,chart=y575.make_core(seed,assets,m,sources)
    try:
        core.load_runtime_state(saved['runtime'],remove_missing_attributes=True)
        torch.random.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        assert state_hash(core)==saved['owner_sha'] and rng_pin()==saved['rng_sha'] and clocks(core)==tuple(saved['clock'])
        assert y575.data_sha256(core.spiking_language_loop.w_projector)==saved['projector_sha']
        oldpole=next(r['stock_pole'] for r in old['transport'] if r['address'][5]==sources[0]['id'])
        m2,c2,_=y575.extend(core,lex,body,m,chart,states,sources,arr(oldpole))
        assert c2.map_sha==old['extension']['after_chart_sha']
        assert state_hash(core)==saved['owner_sha'] and rng_pin()==saved['rng_sha']
        session=dict(memory=m2,chart=c2,reserved=[s['id'] for s in sources]);receipts=[]
        layout=Layout();hs={};proofs={}
        for name in session['reserved']:hs[name],proofs[name]=carrier(m2,y575.key(name),layout)
        assert proofs==saved['source_proofs']
        d['cold_exact']=True;save()
        # Positive gate with original physical chart, then remove the scope.
        with y575.route(core,lex,session,receipts):
            baseline=read(core,held)
        _,ok,q=y575.witnesses(core,baseline,held)
        used=baseline['report']['physical_ticks'];d['physical_ticks']+=used
        d['qualification']=dict(completed=ok,ticks=used,cases=q);save()
        if not ok:d['status']='qualification_refused';save();return
        parent=state_hash(core);rp=rng_pin();clock=clocks(core);W=y575.data_sha256(core.spiking_language_loop.w_projector)
        assert parent==saved['owner_sha'] and rp==saved['rng_sha'] and W==saved['projector_sha']
        snap=core.export_runtime_state();reference={k:v.detach().clone() for k,v in tensors(core).items()}
        rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
        bank=NativeKnowledgeCore(core.moe_cortex.n_columns,layout,capacity=2);bank_pin=bank.fingerprint()
        adapter=PacketTransport(core,bank)
        # Predeclared test0 per source, never selected by held outcome.
        held_eval=[next(c for c in held if c['source']==k) for k in hs]
        stock_poles=type(core).compute_clause_attractor_poles
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True)
            torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
            assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock and bank.fingerprint()==bank_pin
        def measure(typed):
            rows=[];total=0
            n=len(receipts)
            # Remove only external carrier mixing. Retain the original
            # literal/native query guard of Y575 for free evaluation.
            with y575.route(core,lex,session,receipts),scoped(type(core),'compute_clause_attractor_poles',stock_poles):
                for c in held_eval:
                    if typed:
                        with adapter.open(hs[c['source']],budget=2,max_gain=.1,record_dendrites=False) as receipt:
                            r=read(core,[c])
                        w=receipt
                    else:r=read(core,[c]);w=[]
                    total+=r['report']['physical_ticks'];rows.append(dict(case=c['id'],result=r,outcome=outcome(core,[c],r),windows=w))
            assert len(receipts)==n
            d['physical_ticks']+=total;return dict(ticks=total,rows=rows)
        # Exact parent carrier-off baseline already independently measured
        # on this same restored runtime by the RACR run; repeat typed baseline
        # here only (stock baseline 2/4 is in its separate evidence file).
        d['before_typed']=measure(True);save()
        assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock
        fit_cases=[next(c for c in fits if c['source']==k) for k in hs]
        assert not {c['id'] for c in fit_cases}&{c['id'] for c in held}
        chart_n=len(receipts)
        for mode in MODES:
            restore();a=dict(training=[],parent=parent,clock=clock,bank=bank_pin);d['arms'][mode]=a;save()
            for i,c in enumerate(fit_cases):
                begin=clocks(core);start=time.perf_counter();targets=None
                if mode=='geometry_sham':
                    g=d['arms']['genuine']['training'][i]
                    targets={(w['position'],x['tick'],x['zone'],x['kind']):x['dose'] for w in g['windows'] for x in w['deliveries']}
                with teaching_scope(adapter,hs[c['source']],mode,targets) as receipt:
                    stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('nkb3-cold-causal',core.encode_text(c['train']),core.encode_text(c['answer']))],wave_idx=i+3,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
                used=clocks(core)[0]-begin[0];assert used==clocks(core)[1]-begin[1]>0 and bank.fingerprint()==bank_pin and not bank.pages
                for w in receipt:
                    assert not w['acquired'] and not w['resonances']
                    for x in w['deliveries']:
                        assert x['record']==('sham:source_only' if mode=='geometry_sham' else 'source_only')
                        if x['dose']>0:assert x['actual_delta_norm']>0
                d['physical_ticks']+=used;a['training'].append(dict(lesson=i,ticks=used,elapsed=time.perf_counter()-start,updates=int(stats.get('spiking_token_updates',0)),windows=receipt));save()
            a['synaptic_changes']=changes(core,reference);pin=state_hash(core);rpin=rng_pin();cclock=clocks(core)
            a['free_stock']=measure(False);a['free_typed']=measure(True)
            # Retention with original chart is a separate controlled read,
            # NOT an autonomous HKB success.
            assert len(receipts)==chart_n
            with y575.route(core,lex,session,receipts):ret=read(core,held_eval)
            chart_n=len(receipts);used=ret['report']['physical_ticks'];d['physical_ticks']+=used
            a['chart_retention']=dict(ticks=used,rows=[dict(outcome=[x]) for x in outcome(core,held_eval,ret)],raw=ret)
            assert state_hash(core)==pin and rng_pin()==rpin and clocks(core)==cclock and bank.fingerprint()==bank_pin
            a['read_rollback_exact']=True;save()
        d['dose_match']=dose_comparison(d['arms']['genuine'],d['arms']['geometry_sham'])
        restore();d['parent_restored']=True;d['bank_unchanged']=bank.fingerprint()==bank_pin and not bank.pages;d['status']='complete';save()
    except BaseException as ex:
        d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()
    print(seed,d['status'],d['physical_ticks'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.assets,a.checkpoint,a.prior,a.out)
