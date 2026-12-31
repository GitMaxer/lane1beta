"""M98 real HAPT repeat observation replacing a source; no fabricated data.
Independent participant splits; repeat event from another physical
experiment of the same participant in the same annotated transition.
Correction is externally witnessed replacement, not a claim old data wrong.
"""
import argparse,json,zipfile
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES,BEFORE
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .goal_context_owner import transition_source,read
from .goal_field_receipt import admit
from .goal_chart_correction import correct
from .goal_generation_authority import GenerationAuthority

def repeats(path,original):
    if sha256(path.read_bytes()).hexdigest()!=HAPT_SHA:raise ValueError('archive pin')
    out={};cache={}
    with zipfile.ZipFile(path) as z:
        a=np.loadtxt(z.open('RawData/labels.txt'),dtype=int)
        for i,row in enumerate(a):
            e,u,k,s,t=map(int,row)
            if i==0 or k not in PHRASES or (u,k) not in original or (u,k) in out:continue
            prev=a[i-1]
            if prev[0]!=e or prev[2]!=BEFORE[k] or prev[4]!=s-1 or prev[4]-prev[3]+1<64:continue
            key=f'exp{e:02d}:user{u:02d}:samples{s}-{t}'
            if key==original[u,k]['source'] or key.split(':')[0]==original[u,k]['source'].split(':')[0]:continue
            if e not in cache:
                cache[e]=np.column_stack((np.loadtxt(z.open(f'RawData/acc_exp{e:02d}_user{u:02d}.txt')),np.loadtxt(z.open(f'RawData/gyro_exp{e:02d}_user{u:02d}.txt'))))
            x=cache[e]
            if s<=64 or t+64>len(x) or t<=s:continue
            b=x[s-65:s-1];q=x[t:t+64]
            if np.isfinite(b).all() and np.isfinite(q).all():out[u,k]=dict(source=key,before=b.copy(),after=q.copy())
    return out

def run(seed,width,events,users,repeat,n):
    train,held,info=patterns(seed,width,'strict',events,users,n);o=info['owner'];r=info['registry'];rows=info['evidence'];op=o.digest();rp=r.digest();oldkw=dict(expected_owner=op,expected_registry=rp)
    options={(v['source']):(u,k) for (u,k),v in events.items()}
    queries=train+held;results=[]
    for chart in o.charts:
        old=next((x for x in rows if x.group in chart.groups and x.role=='transition_fit' and options[x.group] in repeat),None)
        if old is None:continue
        row=repeat[options[old.group]];new=transition_source(row['source'],old.participant,old.role,old.state,old.goal,row['before'],row['after'])
        a=GenerationAuthority(o,r,**oldkw);oldpin=a.pin()
        for q in queries:assert a.resolve(q['receipt'],q['raw'],q['cue'],q['receipt'].digest()) is not None
        oo,rr,updated,rec=correct(o,r,rows,old.group,new,**oldkw,expected_old_source=old.digest())
        xx,rrc,newpin=a.correct(rows,old.group,new,expected_pin=oldpin,expected_old_source=old.digest())
        assert xx==updated and rrc==rec and newpin.owner==oo.digest() and newpin.registry==rr.digest()
        nk=dict(expected_owner=oo.digest(),expected_registry=rr.digest());changed=unaffected=stale=refreshed=affected=proof_ok=0;delta=[]
        for q in queries:
            x=q['receipt'];oldfield=read(o,r,q['raw'],q['cue'],**oldkw);newfield=read(oo,rr,q['raw'],q['cue'],**nk)
            stale+=int(not a.check_installed(x,q['raw'],q['cue'],installed_pin=oldpin,expected_receipt=x.digest()))
            y=admit(oo,rr,q['raw'],q['cue'],**nk);assert y is not None
            refreshed+=int(a.resolve(y,q['raw'],q['cue'],y.digest()) is not None)
            if old.digest() in x.proof:
                affected+=1;changed+=int(oldfield.vector!=newfield.vector);proof_ok+=int(old.digest() not in y.proof and new.digest() in y.proof)
                delta.append(float(np.linalg.norm(np.asarray(newfield.vector)-oldfield.vector)))
            else:assert oldfield==newfield;unaffected+=1
        # stale CAS and now retired evidence cannot be reused.
        for pin in (oldpin,newpin):
            try:a.correct(rows,old.group,new,expected_pin=pin,expected_old_source=old.digest())
            except ValueError:pass
            else:raise AssertionError('stale correction accepted')
        assert a.pin()==newpin and old.group in oo.retired
        results.append(dict(chart=[old.state,old.goal],affected=affected,changed=changed,unaffected_exact=unaffected,stale_rejected=stale,refreshed=refreshed,source_proof_exact=proof_ok,mean_field_delta=float(np.mean(delta)) if delta else None))
    return dict(seed=seed,width=width,queries=len(queries),corrections=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    path=a.assets/'hapt'/'hapt.zip';ev,users=load(path);repeat=repeats(path,ev);out=[]
    for seed,width in ((86101,256),(86111,512),(98101,256)):
        r=run(seed,width,ev,users,repeat,Native(a.assets,seed));out.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='externally witnessed replacement by actual repeat HAPT observation, exact unrelated chart and receipt lifecycle',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,repeat_count=len(repeat),panels=out),indent=2,sort_keys=True)+'\n')
