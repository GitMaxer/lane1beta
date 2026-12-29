"""Native CA3 revision audit, controlled versioned role map and real native writer."""
import argparse,subprocess,json,time,random,hashlib
from pathlib import Path
from dataclasses import replace
import torch
from fixtures import FAMILIES,TRAIN,HOLDOUT,active,passive
from certificate import fit_pair_maps,canonical_certificate
from revision import Event,UnsafeRevision,TENSORS,ROWS,sha,state,equal,replay,seal,stage_revision,clone,verify_ledger
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.query_preparation import build_ordered_residual
from ziwago.cognition.language.parts.readout_math import ReadoutMath

PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def digest(x):return hashlib.sha256(x).hexdigest()
def unit(x):return torch.nn.functional.normalize(x,p=2,dim=0)
def encoded(c,s):return tuple(c.encode_text(s))
def clock(c):return [int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
def map_for(c,v,p,wrong=False):
    return fit_pair_maps([(encoded(c,active(a,v,b)),encoded(c,passive(b,p,a) if wrong else passive(a,p,b))) for a,b in TRAIN])
def event(c,eid,family,text,label,gain,m):
    ids=encoded(c,text)
    cert=canonical_certificate(ids,[m]) if m is not None else None
    use=ids if cert is None else cert[1]
    raw=unit(c.compute_stimulus_vec64(list(use)))
    q=raw if cert is None else unit(build_ordered_residual(c,c.decode_tokens(list(use)),raw,token_ids=list(use))[0])
    content=tuple(c.clause_content_ids(list(use)) or list(use))
    return Event(eid,family,ids,use,q,content,(label,50256),(label,),gain)
def ep_record(e):
    return dict(eid=e.eid,family=e.family,original=e.original,cue_ids=e.cue_ids,q_sha=sha(e.q),q=e.q.tolist(),content=e.content,response=e.response,response_content=e.response_content,gain=e.gain)
def restore_event(c,e,m):
    # Recover exact original BPE, not a reconstruction from posterior weights.
    text=c.decode_tokens(list(e.original))
    assert encoded(c,text)==e.original
    return event(c,e.eid,e.family,text,e.response[0],e.gain,m)
def compare_cleanup(ro,e):
    qsd=ReadoutMath.compute_cortical_sdr2048(list(e.content),normalize=False)
    q,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(ro,e.q,q_sdr2048=qsd)
    idx=int(ro.last_top_pole_idx)
    return dict(index=idx,score=float(ro.last_top_pole_resonance),q_sha=sha(q),ranked_scores=[float(v) for v,_ in poles],trace=ro.episode_trace(idx),status=ro.episode_trace_status(idx))
def row_eq(a,i,b,j):return all(sha(getattr(a,n)[i])==sha(getattr(b,n)[j]) for n in ROWS)
def ambiguity(ro):return sum(ro.episode_trace_status(i)=='ambiguous' for i in range(len(ro.w_ca3_attractors)))
@torch.no_grad()
def indistinguishable(c,seed):
    e=event(c,'a',-1,'The copper switch is active.',4077,1.5,None)
    a=replace(e,eid='first');b=replace(e,eid='second',response=(7872,50256),response_content=(7872,))
    a2=replace(b,eid='first');b2=replace(a,eid='second')
    x,ax=replay([a,b],[],seed);y,ay=replay([a2,b2],[],seed)
    x1,_=replay([a],[],seed);y1,_=replay([a2],[],seed)
    assert equal(x,y) and not equal(x1,y1)
    return dict(final_equal=equal(x,y),assignment_equal=ax==ay,final=state(x),retained_first_history=x1.episode_trace(0),retained_second_history=y1.episode_trace(0),before_revoke_status=x.episode_trace_status(0))

def fixture(c,fault,order):
    good=[map_for(c,v,p) for v,p in FAMILIES]
    bad=list(good);v,p=FAMILIES[fault];bad[fault]=map_for(c,v,p,True)
    items=[];by_family={}
    for fi,(v,p) in enumerate(FAMILIES):
        seq=[]
        for hi,(x,y) in enumerate(HOLDOUT):
            for direction,(a,b) in enumerate(((x,y),(y,x))):
                label=1200+fi*100+hi*2+direction
                for form,text in [('active',active(a,v,b)),('passive',passive(a,p,b))]:
                    eid=f'{fi}:{hi}:{direction}:{form}'
                    gain=1.0+.125*((fi+hi+direction+(form=='passive'))%5)
                    e=event(c,eid,fi,text,label,gain,bad[fi]);items.append(e);seq.append(eid)
        by_family[fi]=seq
    random.Random(order).shuffle(items)
    revised=[restore_event(c,e,good[e.family]) if e.family==fault else e for e in items]
    # Link intents are stable source event identities, not mutable row indices.
    links=[(seq[i],seq[i+1]) for seq in by_family.values() for i in range(len(seq)-1)]
    links.extend((by_family[i][-1],by_family[(i+1)%3][0]) for i in range(3))
    return items,revised,links,good,bad
@torch.no_grad()
def run_case(c,seed,fault,order):
    events,revised,links,good,bad=fixture(c,fault,order)
    old,assign=replay(events,links,seed);before=state(old);binding=seal(events,assign,links,old)
    oracle,expected=replay(revised,links,seed)
    try:staged,own,meta=stage_revision(old,events,assign,links,binding,revised,seed)
    except UnsafeRevision as exc:
        return dict(seed=seed,fault=fault,order=order,status='refused',reason=str(exc),old=before,unchanged=state(old)==before)
    naive,na,_=stage_revision(old,events,assign,links,binding,revised,seed,repair_usage=False)
    assert state(old)==before
    checks=[]
    for e in revised:
        a=compare_cleanup(staged,e);b=compare_cleanup(oracle,e);n=compare_cleanup(naive,e)
        checks.append(dict(eid=e.eid,equal=a==b,staged=a,oracle=b,expected_response=e.response,correct=a['trace']==list(e.response),naive_score=n['score'],naive_ranked_scores=n['ranked_scores'],naive_selected=n['index'],naive_trace=n['trace'],unaffected=e.eid in meta['kept_event_ids']))
    unchanged_rows=[row_eq(old,assign[eid],staged,own[eid]) for eid in meta['kept_event_ids']]
    # Integrity refusals must not mutate the bank.
    negatives={}
    def refuse(label,fn):
        try:fn()
        except UnsafeRevision as exc:negatives[label]=str(exc)
        else:negatives[label]='unexpected_acceptance'
        assert state(old)==before
    refuse('tamper_receipt',lambda:stage_revision(old,[replace(events[0],gain=events[0].gain+1),*events[1:]],assign,links,binding,revised,seed))
    refuse('missing_receipt',lambda:stage_revision(old,events[1:],assign,links,binding,revised,seed))
    refuse('duplicate_receipt',lambda:stage_revision(old,[events[0],*events[:-1]],assign,links,binding,revised,seed))
    tampered=clone(old,seed);tampered.sdr_column_usage[0]+=.25
    refuse('untracked_usage',lambda:stage_revision(tampered,events,assign,links,binding,revised,seed))
    resealed=seal(events,assign,links,tampered)
    refuse('resealed_untracked_usage',lambda:stage_revision(tampered,events,assign,links,resealed,revised,seed))
    return dict(seed=seed,fault=fault,order=order,status='staged',meta=meta,old=before,staged=state(staged),oracle=state(oracle),naive=state(naive),old_ambiguous=ambiguity(old),new_ambiguous=ambiguity(staged),oracle_ambiguous=ambiguity(oracle),byte_exact=equal(staged,oracle),assignment_exact=own==expected,unaffected_row_exact=all(unchanged_rows),unaffected_rows_checked=len({assign[e] for e in meta['kept_event_ids']}),links_exact=staged.w_ca3_episode_links==oracle.w_ca3_episode_links,naive_exact=equal(naive,oracle),naive_usage_changed_bins=int((naive.sdr_column_usage!=oracle.sdr_column_usage).sum()),naive_usage_max_error=float((naive.sdr_column_usage-oracle.sdr_column_usage).abs().max()),cleanup=checks,negative=negatives,events=[ep_record(e) for e in events],revised_events=[ep_record(e) for e in revised],ownership=assign,revised_ownership=own,links=links,source_unchanged=state(old)==before)
@torch.no_grad()
def cross_control(c,seed):
    # Old incorrect passive maps to reverse; retained correct active is a
    # separate old row. Correction makes the new cue equal to retained row.
    v,p=FAMILIES[0];good=map_for(c,v,p);bad=map_for(c,v,p,True)
    x,y=HOLDOUT[0]
    stable=event(c,'stable',-1,active(x,v,y),1200,1.5,good)
    mutable=event(c,'revise',0,passive(x,p,y),1200,1.5,bad)
    revised=restore_event(c,mutable,good)
    old,assign=replay([stable,mutable],[],seed);before=state(old)
    assert assign['stable']!=assign['revise']
    binding=seal([stable,mutable],assign,[],old)
    try:stage_revision(old,[stable,mutable],assign,[],binding,[stable,revised],seed)
    except UnsafeRevision as exc:refusal=str(exc)
    else:refusal='unexpected_acceptance'
    oracle,own=replay([stable,revised],[],seed)
    return dict(refusal=refusal,source_unchanged=state(old)==before,old_distinct=assign['stable']!=assign['revise'],oracle_merged=own['stable']==own['revise'])
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1);t=time.monotonic()
    rows=[];noninvert=[];cross=[]
    for seed in (71,72):
        c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
        noninvert.append(dict(seed=seed,**indistinguishable(c,seed)));cross.append(dict(seed=seed,**cross_control(c,seed)))
        for fault in range(3):
            for order in (20261229,20261230):
                r=run_case(c,seed,fault,order);rows.append(r);print(seed,fault,order,r['status'],r.get('byte_exact'),r.get('reason'),flush=True)
        assert clock(c)==[0,0,0]
    out=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,physical_ticks=0,torch_version=torch.__version__,fixture_sha256=digest(Path(__file__).with_name('fixtures.py').read_bytes()),plan_sha256=digest(Path(__file__).with_name('PLAN.md').read_bytes()),results=rows,noninvertibility=noninvert,cross_controls=cross,elapsed=time.monotonic()-t)
    with a.out.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(rows),out['elapsed'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
