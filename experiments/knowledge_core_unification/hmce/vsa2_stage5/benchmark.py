"""Actual Wave16 Flat CPU input and exact shared RoleFrameBlock/arrange_slots.
No physical dynamics or training of Flat. Predeclared scope, source spans.
"""
from dataclasses import replace
from pathlib import Path
import argparse,json,random
import numpy as np
import torch
from hashlib import sha256
from ..vsa2_stage3.native_input import ROOT,ASSETS,clocks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from .corpus import rows,expand,VERBS,HELD_EXTRA
from .learner import MODES,Source,Example,fit,route,token_spans,ContextReceipt,digest
from .qualification import FrameQualification,Ledger,Witness,guard
from ..vsa2_residual.role_block_bridge import arrange_slots

def assess(results):
    n=len(results);admit=sum(x['actor'] is not None for x in results)
    correct=sum(x['actor'] is not None and x['actor']==x['expected'] for x in results)
    return dict(n=n,positives=sum(x['expected']!=2 for x in results),accepted=admit,correct=correct,wrong=admit-correct,
                unknown_false_admits=sum(x['expected']==2 and x['actor'] is not None for x in results),
                precision=correct/admit if admit else None)
def run(seed):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    core=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        assert set(core._id_to_token_raw)==set(range(50257))
        start=clocks(core);rs=rows();obs=[];nt=ev=0
        for r in rs:
            ids,spans,p=token_spans(core,r.text,r.mentions,r.predicate)
            x=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
            stock=core.compute_stimulus_vec64(list(ids)).detach().float().cpu().numpy()
            assert core.last_temporal_report['mode']=='normal'
            ev+=core.last_temporal_report['event_count'];nt+=len(ids)
            obs.append(Example(r.group,Source(r.text,ids,spans,p,x,stock),r.actor))
        a=[o for r,o in zip(rs,obs) if r.split=='fit'];b=[o for r,o in zip(rs,obs) if r.split.startswith('cal')]
        held=[(r,o) for r,o in zip(rs,obs) if r.split.startswith('held')]
        arms={}
        for mode in MODES:
            model=fit(a,b,mode);results={};raw=[];controls={}
            for r,o in held:
                src=o.source;rec=ContextReceipt.from_observation('dyadic-event',src.pin,src.views,src.spans)
                def read(s=src,rc=rec,mp=model.pin,sp=src.pin):return route(model,s,rc,expected_model_pin=mp,expected_source_pin=sp)
                q=read()
                if q.actor is not None:
                    assert q.status=='candidate' and q.vector.shape==(256,) and not q.execution_permitted and q.witnessed is None
                    assert np.array_equal(q.vector,arrange_slots(src.views,src.spans,q.actor))
                    if not controls:
                        controls=dict(inferred_scope=read(rc=replace(rec,origin='inferred')).status,
                            wrong_scope=read(rc=replace(rec,context='other')).status,
                            wrong_source=read(sp='a'*64).status,wrong_model=read(mp='b'*64).status,
                            mismatched_view=read(rc=replace(rec,view_sha='c'*64)).status,
                            altered_text=read(s=replace(src,text=src.text+'!')).status)
                winner,margin=model.raw(src)
                raw.append(dict(group=r.group,split=r.split,source_sha=src.pin,expected=r.actor,actor=q.actor,
                    status=q.status,raw_winner=winner,margin=margin,vector_sha=sha256(q.vector.tobytes()).hexdigest() if q.vector is not None else None))
            for split in ('held_known','held_new','held_semantic'):
                results[split]=assess([x for x in raw if x['split']==split])
            results['calibration']=assess([dict(actor=model.classify(o.source),expected=o.actor) for o in b])
            arms[mode]=dict(pin=model.pin,threshold=model.threshold,results=results,controls=controls,raw=raw)
            print(seed,mode,results,flush=True)
        # Independent predicate acquisition source cohorts, never held sentences.
        # Fit/cal source sentences mark only lexical type, not orientation.
        def observe(t,names,verb):
            nonlocal nt,ev
            text,m,p=expand(t,names,verb);ids,spans,p=token_spans(core,text,m,p)
            x=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
            stock=core.compute_stimulus_vec64(list(ids)).detach().float().cpu().numpy()
            nt+=len(ids);ev+=core.last_temporal_report['event_count']
            return Source(text,ids,spans,p,x,stock)
        def cohort(domain):
            return tuple(Witness(f"lex-type:{domain}:{i}:{g}",
                       observe(t,names,verb),'unqualified' if domain=='semantic' else 'directional')
                       for i,verb in enumerate(VERBS[domain])
                       for g,names in enumerate((('Quinn','Harriet'),('Boris','Mae')))
                       for t in ('A V B.','A had P B.','A did not X B.'))
        model=fit(a,b,'mixed');frames=FrameQualification.create(a,b)
        m0=Ledger();base=m0.update(cohort('fit')+cohort('cal'),expected_pin=m0.pin)
        additions=cohort('held')+cohort('semantic')
        updated=base.update(additions,expected_pin=base.pin)
        held_pins={o.source.pin for _,o in held}
        assert not held_pins&{w.source.pin for w in updated.journal}
        def test_generation(memory,subset=held,frame_model=frames):
            gp=digest((model.pin,frame_model.pin,memory.pin));rr=[]
            for r,o in subset:
                src=o.source;rec=ContextReceipt.from_observation('dyadic-event',src.pin,src.views,src.spans)
                q=guard(model,frame_model,memory,src,rec,expected_pin=gp,expected_source_pin=src.pin)
                rr.append(dict(split=r.split,expected=r.actor,actor=q.actor,status=q.status,source_sha=src.pin,
                               vector_sha=sha256(q.vector.tobytes()).hexdigest() if q.vector is not None else None))
            return dict(results={k:assess([x for x in rr if x['split']==k]) for k in ('held_known','held_new','held_semantic')},raw=rr)
        before=test_generation(base);after=test_generation(updated)
        # One contradictory external observation blocks exactly that predicate form.
        first=additions[0];bad=Witness('lex-type-conflict',observe('A V B.',('Tomas','Agnes'),VERBS['held'][0]),'unqualified')
        poisoned=updated.update((bad,),expected_pin=updated.pin)
        conflicted=test_generation(poisoned)
        restored=poisoned.update(revoke=(bad.pin,),expected_pin=poisoned.pin)
        recovered=test_generation(restored)
        withdrawn=restored.update(revoke=tuple(w.pin for w in additions),expected_pin=restored.pin)
        reverted=test_generation(withdrawn)
        assert before['raw']==reverted['raw'] and after['raw']==recovered['raw']
        changed=[(r,s) for r,s in zip(after['raw'],conflicted['raw']) if r!=s]
        affected={o.source.pin for _,o in held if o.source.ids[slice(*o.source.predicate)]==bad.predicate}
        assert all(r['source_sha'] in affected and s['actor'] is None for r,s in changed)
        try: updated.update((bad,),expected_pin=base.pin)
        except ValueError: stale_denied=True
        else: stale_denied=False
        assert stale_denied
        # Truly new structural families are acquired using new external
        # fit/cal groups, never the held source texts or the held metrics.
        def frame_cohort(domain,names):
            return [Example(f"frame-{domain}:{j}:{i}",observe(t,n,VERBS[domain][i]),y)
                    for j,(t,y) in enumerate(HELD_EXTRA) for i,n in enumerate(names)]
        extra_fit=frame_cohort('fit',(('Dmitri','Paola'),('Ester','Nolan')))
        extra_cal=frame_cohort('cal',(('Luis','Petra'),('Sasha','Yvonne')))
        assert not held_pins&{r.source.pin for r in extra_fit+extra_cal}
        more_frames=FrameQualification.create(a+extra_fit,b+extra_cal)
        expanded=test_generation(updated,frame_model=more_frames)
        assert all(r==s for r,s in zip(after['raw'],expanded['raw']) if r['split']!='held_new')
        assert test_generation(updated,frame_model=frames)['raw']==after['raw']
        qualification=dict(expanded_frames=len(more_frames.admitted),new_frame_evidence=len(extra_fit)+len(extra_cal),
            expanded=expanded,old_after_new_frames_exact=True,frames=len(frames.admitted),theta=model.pin,before_pin=base.pin,after_pin=updated.pin,
            external_additions=len(additions),before=before,after=after,conflict=conflicted,restored=recovered,
            reverted=reverted,conflict_localized=len(changed),stale_denied=stale_denied,exact_restore=True,exact_revoke=True)
        print(seed,'qualified',before['results'],after['results'],'localized',len(changed),'expanded',expanded['results'],flush=True)
        assert clocks(core)==start
        return dict(seed=seed,base='635879821aae99caf09a74582ff2cbde66fcccaf',runtime=runtime_package_sha256(ROOT),
                    tokens=nt,codec_events=ev,clocks=start,physical_training=False,rows=len(obs),fit=len(a),cal=len(b),arms=arms,qualification=qualification)
    finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);a=p.parse_args()
    out=[]
    for s in a.seeds:
        out.append(run(s));a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
