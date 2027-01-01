"""Fresh fit/cal and held cohorts. Report unavoidable alias negatives separately."""
from pathlib import Path
import json,sys,resource,itertools
from time import perf_counter
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke,Write
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_sole_jan01.heap_probe import retained
from .metric import Search,MODES,decide
from .world import make,panel,SensorCue,write_packet
FIT=((23301,48,'mixed',.2,False),(23303,48,'sparse',.3,False))
CAL=((23311,48,'dense',.25,False),(23313,48,'mixed',.3,True))
HELD=((23321,64,'mixed',.35,False),(23323,64,'sparse',.5,True),(23327,64,'dense',.5,True),(23329,96,'mixed',.6,True))
CACHE=2<<20
P=Path(__file__).parent
def setup(seed,n,regime,alias_fraction,flat):
    b,f,p,r,a=make(seed,n,regime,alias_fraction);t=perf_counter();g=CompactGate(b,CodecPolicy(('sense',),seed,'flat'if flat else'compact','direct'if flat else'context',n*8192+65536,0 if flat else 256<<10,0 if flat else 128<<10),1<<30)
    c=None if flat else WalshCache(CACHE-(384<<10),0,32<<20,backend='numpy')
    return g,f,p,r,a,c,(perf_counter()-t)*1e3
def arm(g,c,qs):
    s=Search(g.issued,c);a=[];times=[]
    for i in range(0,len(qs),8):
        t=perf_counter();a.extend(s.batch(tuple(q for _,q,_,_ in qs[i:i+8])));times.append((perf_counter()-t)*1e3)
    return a,times
def compare(a,b):
    err=0.;n=0
    for x,y in zip(a,b,strict=True):
        assert x.status==y.status and x.epoch==y.epoch and x.root==y.root and not x.execution_permitted and not y.execution_permitted
        assert tuple(k for k,_,_ in x.rows)==tuple(k for k,_,_ in y.rows)
        for (k,s,p),(j,t,q)in zip(x.rows,y.rows,strict=True):
            assert k==j and p==q and s.keys()==t.keys()
            err=max(err,max(abs(float(s[m])-float(t[m]))for m in s));n+=1
    assert err<1e-8,err
    return dict(max_feature_error=err,eligible_slot_scores=n)
def serialize(a,qs):
    return [dict(kind=kind,expected=k,reference_style=style,rows=f.rows,status=f.status)for f,(kind,q,k,style)in zip(a,qs,strict=True)]
def metrics(rows,mode,p):
    c=dict(positive=0,negative=0,correct=0,wrong=0,false=0,clone_false=0,rejected_positive=0,rejected_negative=0,selected=0,branches={},families={})
    for r in rows:
        k,branch=decide(r['rows'],mode,p);target=r['expected']is not None;correct=k is not None and tuple(k)==tuple(r['expected'])if target else False
        c['positive'if target else'negative']+=1;c['selected']+=int(k is not None);c['branches'][branch]=c['branches'].get(branch,0)+1
        z=c['families'].setdefault(r['kind'],dict(n=0,correct=0,wrong=0,false=0,rejected=0));z['n']+=1
        if k is None:c['rejected_positive'if target else'rejected_negative']+=1;z['rejected']+=1
        elif correct:c['correct']+=1;z['correct']+=1
        elif target:c['wrong']+=1;z['wrong']+=1
        else:
            c['false']+=1;z['false']+=1;c['clone_false']+=int(r['kind']in ('clone_absent','indistinguishable_pair'))
    c['coverage']=c['correct']/max(1,c['positive']);c['risk']=(c['wrong']+c['false'])/max(1,c['selected']);c['identifiable_errors']=c['wrong']+c['false']-c['clone_false'];return c
BASE=dict(maximum=.02,margin=.01,min_n=6,partial_n=5,min_effect=.08,coherence=.09,alias_margin=.002,reference_scatter=.035)
def cal(rows,mode,strict=False,risk5=False):
    # Frozen limited grid. Diagnostic selective risk on identifiable controls;
    # strict variant includes observationally equivalent absent clones.
    best=None
    for mx,mg,co,minn in itertools.product((.008,.015,.025,.04,.07),(.002,.006,.012,.02),(.06,.10), (5,8)):
        p=BASE|dict(maximum=mx,margin=mg,coherence=co,min_n=minn)
        if mode in ('absolute','relative','blend','crossfit','corrected','consensus')and (co!=.06 or minn!=5):continue
        s=metrics(rows,mode,p);errors=s['wrong']+s['false']if strict else s['identifiable_errors']
        if errors and (not risk5 or errors/max(1,s['selected']-s['clone_false'])>.05):continue
        rank=(s['correct'],-s['false'],-mx,mg,minn,-co)
        if best is None or rank>best[0]:best=(rank,p,s)
    if best is None:
        p=BASE|dict(maximum=0.,margin=1.);return dict(params=p,stats=metrics(rows,mode,p))
    return dict(params=best[1],stats=best[2])
def run(seed,n,regime,alias_fraction,shift,train=False):
    flat,f,p,r,a,fc,ft=setup(seed,n,regime,alias_fraction,True);geo,gf,gp,gr,ga,gc,gt=setup(seed,n,regime,alias_fraction,False)
    assert flat.owner.dumps()==geo.owner.dumps()and flat.issued.source_seal==geo.issued.source_seal
    cap=max(flat.allocation()['combined'],geo.allocation()['combined'])*5//4+8192;flat.combined_budget=geo.combined_budget=cap
    qs=panel(seed,f,p,a,72 if train else 96,shift)
    # Strictly indistinguishable pair: exact same wire and source owner,
    # one labeled known and one novel but observationally identical.
    if not train:
        z=next(q for q in qs if q[0]=='clean');qs+= [('indistinguishable_pair',z[1],None,z[3])]
    aa=[];bb=[];ta=[];tb=[]
    for i in range(0,len(qs),8):
        if i%16==0:x,tx=arm(flat,fc,qs[i:i+8]);y,ty=arm(geo,gc,qs[i:i+8])
        else:y,ty=arm(geo,gc,qs[i:i+8]);x,tx=arm(flat,fc,qs[i:i+8])
        aa+=x;bb+=y;ta+=tx;tb+=ty
    same=compare(aa,bb);initial=dict(flat=flat.allocation(),geo=geo.allocation(),widths={str(w):sum(x.width==w for x in geo.issued.pages)for w in (256,512)},geo_cache=gc.accounting(),flat_heap=retained(flat),geo_heap=retained(geo,gc),flat_build_ms=ft,geo_build_ms=gt,flat_batch_ms=ta,geo_batch_ms=tb)
    revisions=[]
    if not train:
        ids=list(f);w=ids[-2];victim=ids[-1];new=Field(tuple((i,63-l,tuple(reversed(q)))for i,l,q in f[w].rows));q=next(z[1]for z in qs if z[0]=='clean')
        for phase in ('revision','revoke'):
            olds=(Search(flat.issued),Search(geo.issued,gc));times={}
            for name,g,rec in (('flat',flat,r),('geo',geo,gr)):
                ops=tuple(Write(write_packet(w,z,new,p[w],1),0)for z in ('red','blue'))if phase=='revision'else tuple(Revoke(z)for z in rec[victim])
                t=perf_counter();d=g.commit(g.prepare(g.issued,ops));assert not g.issued.current();g.issue(g.build_candidate(d),d);times[name]=(perf_counter()-t)*1e3
            assert all(o.batch((q,))[0].status=='stale'for o in olds)
            assert flat.owner.dumps()==geo.owner.dumps()and flat.issued.source_seal==geo.issued.source_seal
            fresh=tuple(x[1]for x in qs[::12][:8]);x=Search(flat.issued).batch(fresh);y=Search(geo.issued,gc).batch(fresh);z=compare(x,y)
            if phase=='revoke':assert all(k[5]!=victim for t in x for k,_,_ in t.rows)
            revisions.append(dict(phase=phase,comparison=z,timing=times,epoch=flat.issued.epoch))
    return dict(seed=seed,n=n,regime=regime,alias_fraction=alias_fraction,shift=shift,cue_sha=sha256(encode([(k,q.wire())for k,q,_,_ in qs])).hexdigest(),cap=cap,comparison=same,initial=initial,flat=serialize(aa,qs),geo=serialize(bb,qs),revisions=revisions,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def main():
    arg=sys.argv[1]
    if arg=='fit':
        out=[]
        for x in FIT+CAL:
            y=run(*x,train=True);out.append(y);print('fit/cal',x,y['comparison'],flush=True)
        fr=[r for x in out[:len(FIT)]for r in x['flat']];cr=[r for x in out[len(FIT):]for r in x['flat']]
        # Both honest zero-error-identifiable and all-negative strict
        # policies; neither tuned on held.
        policies={label:{m:cal(cr,m,strict=label=='strict_all',risk5=label=='identifiable_risk5')for m in MODES}for label in ('identifiable','strict_all','identifiable_risk5')}
        result=dict(policies=policies,fit={label:{m:metrics(fr,m,g['params'])for m,g in z.items()}for label,z in policies.items()})
        (P/'frozen.json').write_text(json.dumps(result,indent=2)+'\n');(P/'fit_cal.json').write_text(json.dumps(out,indent=2)+'\n')
        print({l:{m:(v['stats']['correct'],v['stats']['wrong'],v['stats']['false'],v['stats']['clone_false'])for m,v in z.items()}for l,z in policies.items()},flush=True)
    else:
        i=int(arg);p=json.loads((P/'frozen.json').read_text())['policies'];x=run(*HELD[i]);x['frozen']=p;x['results']={mode:{label:{m:metrics(x[mode],m,z['params'])for m,z in pol.items()}for label,pol in p.items()}for mode in ('flat','geo')};assert x['results']['flat']==x['results']['geo']
        (P/('held_'+str(x['seed'])+'.json')).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
        print(x['seed'],x['comparison'],{l:{m:(v['correct'],v['wrong'],v['false'],v['clone_false'])for m,v in z.items()}for l,z in x['results']['flat'].items()},flush=True)
if __name__=='__main__':main()
