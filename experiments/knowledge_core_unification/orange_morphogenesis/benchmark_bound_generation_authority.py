"""M106 source-current prepared binding authority, exact full oracle parity."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .goal_generation_authority import GenerationAuthority
from .charted_field_binding import prepare,bind,requalify
from .goal_context_owner import transition_source
from .benchmark_goal_chart_correction import repeats

def run(seed,width,ev,users,repeat,n):
    tr,te,info=patterns(seed,width,'strict',ev,users,n);o=info['owner'];r=info['registry'];rows=info['evidence'];kw=dict(expected_owner=o.digest(),expected_registry=r.digest());p=prepare(o,r,**kw,namespace=seed);pp=p.digest()
    a=GenerationAuthority(o,r,**kw);pin=a.pin();assert a.prepare_binding(seed)==pp;qs=tr+te;bs=[];bindfast=[];bindslow=[]
    for q in qs:
        rec=q['receipt'];rp=rec.digest()
        for fast in ((True,False) if len(bs)%2 else (False,True)):
            t=time.perf_counter()
            if fast:b=a.bind_field(rec,q['raw'],q['cue'],expected_plan=pp,expected_receipt=rp);bindfast.append(time.perf_counter()-t)
            else:c=bind(p,o,r,rec,q['raw'],q['cue'],**kw,expected_plan=pp,expected_receipt=rp);bindslow.append(time.perf_counter()-t)
        assert b==c and b is not None;bs.append(b)
    slow=[];fast=[];exact=0
    for i,(q,b) in enumerate(zip(qs,bs)):
        rec=q['receipt'];rp=rec.digest();bp=b.digest()
        for raw,cue in ((q['raw'],q['cue']),(q['raw']+.001,q['cue']),(q['raw'],q['cue']+.001)):
            for mode in ((False,True) if i%2 else (True,False)):
                t=time.perf_counter()
                if mode:x=a.check_bound(rec,b,raw,cue,installed_pin=pin,expected_plan=pp,expected_receipt=rp,expected_bound=bp);fast.append(time.perf_counter()-t)
                else:y=requalify(p,o,r,rec,b,raw,cue,**kw,expected_plan=pp,expected_receipt=rp,expected_bound=bp) is not None;slow.append(time.perf_counter()-t)
            assert x==y;exact+=1
    src={v['source']:k for k,v in ev.items()};old=next(x for x in rows if x.role=='transition_fit' and x.group in src and src[x.group] in repeat);row=repeat[src[old.group]];new=transition_source(row['source'],old.participant,old.role,old.state,old.goal,row['before'],row['after'])
    _,_,newpin=a.correct(rows,old.group,new,expected_pin=pin,expected_old_source=old.digest());newpp=a.prepare_binding(seed);assert newpp!=pp
    stale=sum(not a.check_bound(q['receipt'],b,q['raw'],q['cue'],installed_pin=pin,expected_plan=pp,expected_receipt=q['receipt'].digest(),expected_bound=b.digest()) for q,b in zip(qs,bs))
    assert stale==len(qs) and newpin.generation==pin.generation+1
    return dict(seed=seed,width=width,installed=len(qs),exact=exact,stale_rejected=stale,bind_speedup=float(np.median(bindslow)/np.median(bindfast)),check_speedup=float(np.median(slow)/np.median(fast)),median_full_check_s=float(np.median(slow)),median_fast_check_s=float(np.median(fast)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();path=a.assets/'hapt'/'hapt.zip';ev,users=load(path);rr=repeats(path,ev);out=[]
    for seed,width in ((86101,256),(86111,512),(98101,256)):
        r=run(seed,width,ev,users,rr,Native(a.assets,seed));out.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='current authorized source plan and registered receipt; exact binding/requalification, no proof bypass',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
