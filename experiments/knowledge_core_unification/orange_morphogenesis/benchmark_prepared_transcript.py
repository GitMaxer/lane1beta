"""M177 actual HAPT complete transcript, exact source-owned tick admission.
CPU check benchmark only; no full-runtime or energy acceleration claim."""
import argparse,json,time
from pathlib import Path
from .benchmark_demonstration_lifecycle import prepare
from .benchmark_transcript_native_flat import data
from .benchmark_hapt_effects import load,HAPT_SHA
from .active_demonstration_authority import retire,DemonstrationAuthority
from .demonstration_transcript import resolve,admit
from .transcript_generation_authority import TranscriptGenerationAuthority
def run(seed,events,users,ids,rep,grammar,lexical):
    au,reg,o,rows,frames,kw,train,held=data(None,seed,events,users,ids,rep,grammar,lexical)
    if not held:return dict(seed=seed,eligible=0)
    k={w:v for w,v in kw.items() if w!='min_participants'};a=TranscriptGenerationAuthority(o,reg,rows,frames,**k);p=a.pin()
    cases=[]
    for v in held:
        r=v['receipt'];q=v['request'];cg=v['cg'];tg=v['tg']
        r2=a.issue(q,cg,tg,min_participants=2,expected=p);assert r==r2 and r.digest()==r2.digest()
        cases.extend(((r,q,cg,tg),(r,q+(0,),cg,tg),(r,q,cg,tg[:-1])))
    def full(c):
        r,q,cg,tg=c;return resolve(au,r,q,cg,tg,expected_receipt=r.digest(),**kw) is not None
    def fast(c):
        r,q,cg,tg=c
        with a.tick_guard(r,q,cg,tg,min_participants=2,expected=p,expected_receipt=r.digest()) as ok:return ok
    t=time.perf_counter();truth=[full(c) for _ in range(3) for c in cases];full_time=time.perf_counter()-t
    t=time.perf_counter();got=[fast(c) for _ in range(3) for c in cases];fast_time=time.perf_counter()-t
    assert truth==got
    target=held[0]['tg'][0];p2=a.retire_frame(target,expected=p)
    nf=retire(frames,target,expected=k['expected_frames']);nk=dict(k,expected_frames=nf.digest());new=DemonstrationAuthority(o,reg,rows,nf,**nk)
    stale=affected=unrelated=0
    for v in held:
        r=v['receipt'];q=v['request'];cg=v['cg'];tg=v['tg']
        assert not a.check(r,q,cg,tg,min_participants=2,expected=p,expected_receipt=r.digest());stale+=1
        rr=a.issue(q,cg,tg,min_participants=2,expected=p2);ref=admit(new,q,cg,tg,min_participants=2,**nk);assert rr==ref
        if target in tg:assert rr is None;affected+=1
        else:assert rr is not None and rr.field==r.field and rr.proof==r.proof;unrelated+=1
    return dict(seed=seed,eligible=len(held),comparisons=len(got),full_seconds=full_time,guard_seconds=fast_time,speed_ratio=full_time/fast_time,stale_rejected=stale,affected_refused=affected,unrelated_exact=unrelated)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ids,rep,grammar,lexical,info=prepare(a.assets);events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (171101,171111,171121,171131,171141,171151):
        z=run(seed,events,users,ids,rep,grammar,lexical);rows.append(z);print(z,flush=True)
    a.out.write_text(json.dumps(dict(scope='guard admission CPU only, not full organism; lock through physical tick contract; current source retire invalidates prepared receipts',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
