"""NKB5 physical native test: revised factual source, trajectory transactions.

Every arm starts at the same exact qualified owner. FIT trajectory decisions
are target-free; separate HELD transfer only after final commit/rollback.
The factual revision and its associated taught label are distinct evidence.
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
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from experiments.knowledge_core_unification.nkb3_unified.causal_native import teaching_scope,changes,tensors
from experiments.knowledge_core_unification.nkb3_unified.cold_plasticity import PacketTransport
from ziwago.app.data import TokenizedDialogPair
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout
from ziwago.cognition.language.phase_credit import observe_self,self_anchors,EndogenousMargins,phase_plasticity
from ziwago.cognition.language.trajectory_credit import DifferentialMargins,Trajectory,trajectory_gate
from .authority import qualify_revision,literal_source

MODES=('stock','phase_guard','differential_open','trajectory_guard','evidence_release')
TRANSACTIONAL=('trajectory_guard','evidence_release')


def run(seed,assets,checkpoint,prior,out):
    assert not out.exists();d=dict(seed=seed,status='running',scope='source revision and physical trajectory-qualified native plasticity',physical_ticks=0,arms={},tick_ledger=[])
    def save():
        t=out.with_suffix('.partial');t.write_text(json.dumps(d,allow_nan=False,separators=(',',':')));t.replace(out)
    save();old=json.loads(prior.read_text());assert old['seed']==seed and old['held']['C']['all_complete']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False) # private trusted own owner
    body,m,states,sources,fits,held=y575.fixture(seed);core,lex,chart=y575.make_core(seed,assets,m,sources)
    def pin():return state_hash(core),rng_pin(),clocks(core)
    def snap():return (core.export_runtime_state(),torch.random.get_rng_state(),np.random.get_state(),random.getstate(),pin())
    def restore(s):
        core.load_runtime_state(s[0],remove_missing_attributes=True);torch.random.set_rng_state(s[1]);np.random.set_state(s[2]);random.setstate(s[3]);assert pin()==s[4]
    def counted(label,fn):
        actual=0;original=core.life.tick;start=time.perf_counter()
        def tick(*a,**kw):
            nonlocal actual
            t=clocks(core)
            try:return original(*a,**kw)
            finally:
                c=clocks(core);assert c[0]-t[0]==c[1]-t[1]>=0;actual+=c[0]-t[0]
        ok=False
        try:
            with scoped(core.life,'tick',tick):r=fn()
            ok=True;return r,actual
        finally:
            d['physical_ticks']+=actual;d['tick_ledger'].append(dict(label=label,ticks=actual,completed=ok,seconds=time.perf_counter()-start));save()
    try:
        core.load_runtime_state(saved['runtime'],remove_missing_attributes=True);torch.random.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        assert pin()==(saved['owner_sha'],saved['rng_sha'],tuple(saved['clock'])) and y575.data_sha256(core.spiking_language_loop.w_projector)==saved['projector_sha']
        pole=next(r['stock_pole'] for r in old['transport'] if r['address'][5]==sources[0]['id']);m2,c2,_=y575.extend(core,lex,body,m,chart,states,sources,arr(pole));assert c2.map_sha==old['extension']['after_chart_sha'] and pin()==(saved['owner_sha'],saved['rng_sha'],tuple(saved['clock']))
        session=dict(memory=m2,chart=c2,reserved=[s['id'] for s in sources]);receipts=[];layout=Layout();keys=[y575.key(s['id']) for s in sources]
        q0={k[5]:QualifiedPacket.issue(m2,k) for k in keys};p0={n:carrier(m2,q.address,layout) for n,q in q0.items()};assert {n:p[1] for n,p in p0.items()}==saved['source_proofs'];d['cold_exact']=True;save()
        def gate():
            with y575.route(core,lex,session,receipts):return read(core,held)
        baseline,used=counted('chart_positive_gate',gate);_,ok,checks=y575.witnesses(core,baseline,held);assert used==baseline['report']['physical_ticks'];d['qualification']=dict(completed=ok,ticks=used,cases=checks,raw=baseline);save()
        if not ok:d['status']='qualification_refused';save();return
        parent=snap();assert parent[4]==(saved['owner_sha'],saved['rng_sha'],tuple(saved['clock']));ref={k:v.detach().clone() for k,v in tensors(core).items()};bank=NativeKnowledgeCore(core.moe_cortex.n_columns,layout,capacity=2);bank_pin=bank.fingerprint();adapter=PacketTransport(core,bank)
        revised,stable=[s['id'] for s in sources];fits1=[next(v for v in fits if v['source']==n and v['id'].endswith('fit1')) for n in (revised,stable)]
        probes=[]
        for c in fits1:
            probes.append(c);probes.append(dict(c,id=c['source']+'-inspect',test=f'Inspect the recorded measurement of source {c["source"]}.'))
        # New reference label is defined by a predeclared distinct symbol, not
        # inferred from a selected native answer or HELD. Facts encode geometry,
        # not these arbitrary lexical labels. Only the native lesson sees target.
        third=next(v for v in ('amber','marble','velvet') if 'copper '+v not in {s['answer'] for s in sources})
        replacement='copper '+third
        teach=[dict(next(v for v in fits if v['source']==revised and v['id'].endswith('fit0')),answer=replacement),next(v for v in fits if v['source']==stable and v['id'].endswith('fit0'))]
        held_eval=[dict(c,answer=replacement if c['source']==revised else c['answer']) for c in held]
        eval_ids={c['id']:tuple(core.encode_text(c['answer'])) for c in probes+held_eval}
        for c in teach:
            ids=core.encode_text(c['answer']);assert len(ids)==2 and not set(ids)&set(core.encode_text(c['train']))
        assert set(v['id'] for v in probes).isdisjoint(v['id'] for v in held_eval+teach)
        now=core.export_runtime_state(reuse_tensors=True,versions={});changed=[k for k in now if y575.data_sha256(now[k])!=y575.data_sha256(parent[0][k])];assert set(changed)<={'bpe_cache'} and pin()[1:]==parent[4][1:];del now;restore(parent)
        d['tokenizer_preflight_rollback']=True;save()
        def outcome(c,r):
            q=qualified(r['rows'],eval_ids[c['id']],eos=core.eos_token_id);n=r['report']['rows'][0]
            return dict(prefix=q['observed_prefix'],native_eos=n['learned_eos'],complete=bool(q['completed'] and n['completed_correct'] and n['learned_eos']))
        def measure(cases,memory,qs,ps,label,*,observe=False):
            rows=[];trajectories=[];total=0;before=pin()
            for c in cases:
                q=qs[c['source']];h=ps[c['source']][0];observed=[];w=[]
                def physical():
                    nonlocal observed,w
                    with teaching_scope(adapter,h,'genuine') as w,literal_source(core,lex,memory,q,layout):
                        if observe:
                            with observe_self(core) as observed:return read(core,[c])
                        return read(core,[c])
                r,n=counted(label+':'+c['id'],physical);assert n==r['report']['physical_ticks'] and pin()==before and bank.fingerprint()==bank_pin;total+=n
                aa=()
                if observe:
                    decisions=r['report']['rows'][0]['raw_decisions'];assert [x['physical_observation']['frame_ticks'] for x in decisions]==[list(o.ticks) for o in observed]
                    aa=self_anchors(core,observed,w,[x['selected'] for x in decisions]);
                    if aa:trajectories.append(Trajectory(c['id'],q.address,q.packet.source_pin,aa))
                rows.append(dict(case=c['id'],source=c['source'],outcome=outcome(c,r),result=r,windows=w,anchors=len(aa),role_mass=[a.role_mass for a in aa],margin=[a.margin for a in aa]))
            return dict(ticks=total,rows=rows),tuple(trajectories)
        d['initial_fit'],initial=measure(probes,m2,q0,p0,'initial_fit',observe=True);d['initial_anchors']=sum(len(t.anchors) for t in initial);save()
        if {t.address[5] for t in initial}!={revised,stable}:
            d['status']='trajectory_admission_refused';save();return
        # Same factual owner, exact same directed address; two independent
        # existing provenance groups revise the relation field, no answer in M.
        revised_state={k:tuple(v[i] for i in (1,2,0)) for k,v in states[revised].items()};receipts2=record(body,'obs-'+revised,revised,revised_state,revision=1);assert len(receipts2)==2 and not m2.current();m3=m2.refresh()
        q1={k[5]:QualifiedPacket.issue(m3,k) for k in keys};p1={n:carrier(m3,q.address,layout) for n,q in q1.items()};evidence=qualify_revision(m3,q0[revised],q1[revised],layout)
        stale_refused=False
        try:q0[revised].validate(m3)
        except ValueError:stale_refused=True
        assert stale_refused and q0[stable].pins==q1[stable].pins and np.max(abs(q0[stable].packet.h()-q1[stable].packet.h()))<1e-8
        assert pin()==parent[4] and bank.fingerprint()==bank_pin;d['revision']=dict(groups=evidence.groups,delta=evidence.delta,stale_refused=stale_refused,stable_unchanged=True,role=evidence.role,old_chart_stale=c2.generation!=m3.generation);save()
        # Only the predeclared originally qualified probes constrain transactions.
        qualified_probes=[c for c in probes if any(t.key==c['id'] for t in initial)]
        d['before_revised_fit'],after_revision=measure(qualified_probes,m3,q1,p1,'before_revised_fit',observe=True);d['revision_only_gate']=trajectory_gate(initial,after_revision);d['before_held'],_=measure(held_eval,m3,q1,p1,'before_held');save();assert pin()==parent[4]
        for mode in MODES:
            restore(parent);a=dict(lessons=[],mode=mode);d['arms'][mode]=a;save();current=initial
            fixed=EndogenousMargins(core,[v for t in initial for v in t.anchors],capacity=24) if mode in ('stock','phase_guard') else DifferentialMargins(core,initial) if mode=='differential_open' else None
            for i,c in enumerate(teach):
                pre=snap();lesson=dict(kind='revision' if i==0 else 'stable_rehearsal',attempts=[],accepted=False);a['lessons'].append(lesson);save()
                for scale in ((1.,.25) if mode in TRANSACTIONAL else (1.,)):
                    assert pin()==pre[4];h=p1[c['source']][0];q=q1[c['source']];q.validate(m3)
                    g=fixed if fixed is not None else DifferentialMargins(core,current,evidence=evidence if mode=='evidence_release' else None,live_address=q.address,live_carrier=h.fingerprint,scale=scale)
                    # Scope still uses the original native SLL writer and only
                    # gates representation/Mesh synapse in all non-stock arms.
                    credit=[];windows=[];begin=clocks(core);ti=time.perf_counter()
                    def train():
                        nonlocal credit,windows
                        pp=core.encode_text(c['train']);plan=lex.plan(pp,expected_bytes=(' '+c['train'].strip()).encode(),expected_tokenizer_sha=lex.tokenizer_sha)
                        assert [l.text for l in plan.lexemes if l.text in session['reserved']]==[c['source']]
                        with phase_plasticity(core,g,'stock' if mode=='stock' else 'phase_guard') as credit,teaching_scope(adapter,h,'genuine') as windows:
                            return core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('nkb5-native-trajectory',pp,core.encode_text(c['answer']))],wave_idx=i+3,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
                    stats,n=counted(mode+':teach:'+str(i)+':'+str(scale),train);assert n==clocks(core)[0]-begin[0]==clocks(core)[1]-begin[1]>0 and bank.fingerprint()==bank_pin and not bank.pages
                    assert all(not w['acquired'] and not w['resonances'] and all(x['record']=='source_only' for x in w['deliveries']) for w in windows)
                    assert sum(r['native_updated'] for r in credit)==int(stats.get('spiking_token_updates',0))
                    release=tuple(sorted(getattr(g,'released_slots',())));attempt=dict(scale=scale,ticks=n,elapsed=time.perf_counter()-ti,credit=credit,windows=windows,released=release,updates=int(stats.get('spiking_token_updates',0)));lesson['attempts'].append(attempt);save()
                    post=pin();attempt['probe'],new=measure(qualified_probes,m3,q1,p1,mode+':probe:'+str(i)+':'+str(scale),observe=True);assert pin()==post
                    verdict=trajectory_gate(current,new,release);attempt['gate']=verdict
                    violations=sum(r['update']['floor_violations'] for r in credit if r['update'] is not None)
                    accept=mode not in TRANSACTIONAL or (verdict['accepted'] and violations==0)
                    attempt['committed']=accept
                    if accept:
                        lesson['accepted']=True
                        if mode in TRANSACTIONAL:current=new
                        save();break
                    restore(pre);attempt['rollback_exact']=pin()==pre[4];save()
                del pre
            a['synaptic_changes']=changes(core,ref);post=pin();a['held'],_=measure(held_eval,m3,q1,p1,mode+':held');assert pin()==post and bank.fingerprint()==bank_pin;a['read_rollback_exact']=True;save()
        restore(parent);d['parent_restored']=True;d['bank_unchanged']=bank.fingerprint()==bank_pin and not bank.pages;d['status']='complete';save()
    except BaseException as ex:
        d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()
    print(seed,d['status'],d['physical_ticks'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(28461,28463),required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.checkpoint,a.prior,a.out)
