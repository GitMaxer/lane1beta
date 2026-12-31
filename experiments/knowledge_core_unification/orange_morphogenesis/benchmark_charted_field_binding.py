"""M104 current source isometry/semantic-proof benchmark using real HAPT."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .goal_field_receipt import admit
from .goal_context_owner import transition_source
from .goal_chart_correction import correct
from .benchmark_goal_chart_correction import repeats
from .charted_field_binding import prepare,bind,requalify

def run(seed,width,ev,users,repeat,n):
    tr,te,info=patterns(seed,width,'strict',ev,users,n);o=info['owner'];r=info['registry'];rows=info['evidence'];kw=dict(expected_owner=o.digest(),expected_registry=r.digest());p=prepare(o,r,**kw,namespace=seed);pp=p.digest()
    qs=tr+te;z=[];checks=0;bad=0;norm=0.;inverse=0
    for q in qs:
        rec=q['receipt'];qk=dict(**kw,expected_plan=pp,expected_receipt=rec.digest())
        b=bind(p,o,r,rec,q['raw'],q['cue'],**qk);assert b is not None
        m=next(m for m in p.maps if (m.state,m.goal)==b.chart)
        inverse+=int(m.inverse(b.field)==rec.field)
        key='directed:'+':'.join(b.chart);rng=np.random.default_rng(int.from_bytes(sha256(f'{seed}:{key}'.encode()).digest()[:8],'little'));expected=np.asarray(rec.field)[rng.permutation(width)]*rng.choice((-1.,1.),size=width)
        checks+=int(np.array_equal(expected,b.field))
        a=np.asarray(rec.field);c=np.asarray(b.field);norm=max(norm,abs(float(a@a-c@c)))
        assert requalify(p,o,r,rec,b,q['raw'],q['cue'],**qk,expected_bound=b.digest())==b.field
        bad+=int(bind(p,o,r,rec,q['raw'],q['cue']+.001,**qk) is None)
        z.append(b)
    src={v['source']:k for k,v in ev.items()};results=[]
    for chart in o.charts:
        old=next((x for x in rows if x.group in chart.groups and x.role=='transition_fit' and x.group in src and src[x.group] in repeat),None)
        if old is None:continue
        row=repeat[src[old.group]];new=transition_source(row['source'],old.participant,old.role,old.state,old.goal,row['before'],row['after'])
        oo,rr,_,_=correct(o,r,rows,old.group,new,**kw,expected_old_source=old.digest(),local_only=True);nk=dict(expected_owner=oo.digest(),expected_registry=rr.digest());pn=prepare(oo,rr,**nk,namespace=seed);npin=pn.digest()
        assert all((a.permutation,a.signs)==(b.permutation,b.signs) for a,b in zip(p.maps,pn.maps))
        stale=affected=unaffected=exact=0
        for q,b in zip(qs,z):
            rec=q['receipt'];stale+=int(bind(p,oo,rr,rec,q['raw'],q['cue'],**nk,expected_plan=pp,expected_receipt=rec.digest()) is None)
            nr=admit(oo,rr,q['raw'],q['cue'],**nk);assert nr is not None
            nb=bind(pn,oo,rr,nr,q['raw'],q['cue'],**nk,expected_plan=npin,expected_receipt=nr.digest());assert nb is not None
            if old.digest() in rec.proof:
                assert b.chart==nb.chart and b.field!=nb.field;affected+=1
                rawdiff=np.asarray(nr.field)-rec.field;encdiff=np.asarray(nb.field)-b.field
                exact+=int(abs(float(rawdiff@rawdiff-encdiff@encdiff))<1e-10)
            else:assert b.field==nb.field;unaffected+=1
        results.append(dict(chart=[chart.state,chart.goal],affected=affected,unaffected_exact=unaffected,stale_rejected=stale,correction_norm_exact=exact))
    return dict(seed=seed,width=width,queries=len(qs),reference_exact=checks,inverse_exact=inverse,changed_cue_rejected=bad,norm_max_error=norm,corrections=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();path=a.assets/'hapt'/'hapt.zip';ev,users=load(path);rr=repeats(path,ev);out=[]
    for seed,width in ((86101,256),(86111,512),(98101,256)):
        r=run(seed,width,ev,users,rr,Native(a.assets,seed));out.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='exact chart isometry and inverse, source-current requalification/revision, real HAPT',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
