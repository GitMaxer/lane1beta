"""Frozen fit/cal/held selective retrieval. Source ledgers never infer cues."""
import sys,json,resource
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_sole_jan01.heap_probe import retained
from .metric import Cue,Search,MODES,ranking,choose
from .world import make,panel,write_packet
FIT=((23101,48,'mixed',False),(23103,48,'sparse',False))
CAL=((23111,48,'dense',False),(23113,48,'mixed',True))
HELD=((23121,64,'mixed',False),(23123,64,'sparse',True),(23127,64,'dense',True),(23129,96,'mixed',True))
CACHE=2<<20
def setup(seed,n,regime,flat):
    b,f,p,r=make(seed,n,regime);t=perf_counter();g=CompactGate(b,CodecPolicy(('sense',),seed,'flat'if flat else'compact','direct'if flat else'context',n*8192+65536,0 if flat else 256<<10,0 if flat else 128<<10),1<<30)
    cache=None if flat else WalshCache(CACHE-(384<<10),0,32<<20,backend='numpy')
    return g,f,p,r,cache,(perf_counter()-t)*1e3
def serial(frames,queries):
    out=[]
    for f,(kind,q,k)in zip(frames,queries,strict=True):
        row=dict(kind=kind,expected=k,status=f.status,n=len(f.rows),metrics={})
        for m in MODES:
            r=ranking(f,m);row['metrics'][m]=dict(best=r[0][0]if r else None,gap=r[1][0]-r[0][0]if len(r)>1 else None,key=r[0][1]if r else None,correct=bool(r and r[0][1]==k))
        out.append(row)
    return out
def arm(g,c,queries):
    s=Search(g.issued,c);frames=[];times=[]
    for i in range(0,len(queries),8):
        t=perf_counter();frames.extend(s.batch(tuple(q for _,q,_ in queries[i:i+8])));times.append((perf_counter()-t)*1e3)
    return frames,times
def summarize(rows,mode,maximum,margin):
    out=dict(positive=0,negative=0,correct=0,wrong=0,false_negative_target=0,refused_positive=0,refused_negative=0,selected=0)
    for r in rows:
        x=r['metrics'][mode];target=r['expected']is not None;out['positive'if target else'negative']+=1
        selected=x['best']is not None and x['best']+1e-8<maximum and (x['gap']is None or x['gap']>margin+2e-8)
        if selected:
            out['selected']+=1
            if target and x['correct']:out['correct']+=1
            elif target:out['wrong']+=1
            else:out['false_negative_target']+=1
        else:out['refused_positive'if target else'refused_negative']+=1
    out['risk']=(out['wrong']+out['false_negative_target'])/max(1,out['selected']);out['coverage']=out['correct']/max(1,out['positive']);return out
def calibrate(rows,mode):
    # Fixed grid, same selection criterion for all metrics; maximize correct
    # coverage under zero observed false admits in CAL. Report finite-sample
    # risk, never claim certified population risk or tune on held.
    grid=[]
    for maximum in (.005,.01,.02,.03,.05,.08,.12,.18,.25,.35,.5,.75,1.01):
        for margin in (.0001,.001,.003,.006,.01,.02,.04,.08,.12,.18):
            r=summarize(rows,mode,maximum,margin)
            if r['wrong']==r['false_negative_target']==0:grid.append((r['correct'],-maximum,margin,r))
    if not grid:return dict(maximum=0.,margin=1.,stats=summarize(rows,mode,0.,1.))
    _,neg,m,r=max(grid,key=lambda x:x[:3]);return dict(maximum=-neg,margin=m,stats=r)
def compare(a,b):
    err=0.;n=0
    for x,y in zip(a,b,strict=True):
        assert x.status==y.status and x.epoch==y.epoch and x.source_seal==y.source_seal and not x.execution_permitted and not y.execution_permitted
        assert tuple(k for k,_,_ in x.rows)==tuple(k for k,_,_ in y.rows)
        for (k,s,p),(j,t,q)in zip(x.rows,y.rows,strict=True):
            assert k==j and p==q
            err=max(err,max(abs(s[m]-t[m])for m in MODES));n+=1
    assert err<1e-8,err
    return dict(max_metric_error=err,eligible_slot_scores=n)
def run(seed,n,regime,shift,train=False):
    flat,f,p,r,fc,ft=setup(seed,n,regime,True);geo,gf,gp,gr,gc,gt=setup(seed,n,regime,False)
    assert flat.owner.dumps()==geo.owner.dumps() and flat.issued.source_seal==geo.issued.source_seal
    cap=max(flat.allocation()['combined'],geo.allocation()['combined'])*5//4+8192
    flat.combined_budget=geo.combined_budget=cap
    qs=panel(seed,f,p,64 if train else 96,shift)
    # Interleave blocks to reduce process scheduling bias.
    a=[];b=[];ta=[];tb=[]
    for i in range(0,len(qs),8):
        af,bf=(lambda:arm(flat,fc,qs[i:i+8])),(lambda:arm(geo,gc,qs[i:i+8]))
        if i%16==0:x,tx=af();y,ty=bf()
        else:y,ty=bf();x,tx=af()
        a.extend(x);b.extend(y);ta+=tx;tb+=ty
    same=compare(a,b);fs=serial(a,qs);gs=serial(b,qs);assert all(x['expected']==y['expected'] for x,y in zip(fs,gs))
    initial=dict(flat=flat.allocation(),geo=geo.allocation(),widths={str(w):sum(x.width==w for x in geo.issued.pages)for w in (256,512)},geo_cache=gc.accounting(),flat_heap=retained(flat),geo_heap=retained(geo,gc),flat_build_ms=ft,geo_build_ms=gt,flat_batch_ms=ta,geo_batch_ms=tb)
    # Source mutation controls: local revision and revoke; no old session
    # can propose after epoch change, even if old payload survives.
    revisions=[]
    if not train:
        ids=list(f);w=ids[2];victim=ids[-1];new=Field(tuple((i,63-l,tuple(reversed(q)))for i,l,q in f[w].rows));q=Cue('lab',(p[w][1],),7,'sense','agent','patient',new)
        for phase in ('revision','revoke'):
            oldflat=Search(flat.issued);oldgeo=Search(geo.issued,gc);timing={}
            for name,g,receipts in (('flat',flat,r),('geo',geo,gr)):
                ops=tuple(Write(write_packet(w,z,new,p[w],1),0)for z in ('red','blue'))if phase=='revision'else tuple(Revoke(x)for x in receipts[victim])
                t=perf_counter();d=g.commit(g.prepare(g.issued,ops));assert not g.issued.current();candidate=g.build_candidate(d);g.issue(candidate,d);timing[name]=(perf_counter()-t)*1e3;assert g.issued.current()
            assert oldflat.search(q).status==oldgeo.search(q).status=='stale'
            assert flat.owner.dumps()==geo.owner.dumps()and flat.issued.source_seal==geo.issued.source_seal
            rs=panel(seed+1,{k:factual(flat.owner,_probe(key(k,p[k]))).paired for k in f if phase=='revision'or k!=victim},p,8,False)
            a1=Search(flat.issued).batch((q,*tuple(x[1]for x in rs[:7])));b1=Search(geo.issued,gc).batch((q,*tuple(x[1]for x in rs[:7])))
            same1=compare(a1,b1);assert all(k[5]!=victim for z in a1 for k,_,_ in z.rows)if phase=='revoke'else True
            revisions.append(dict(phase=phase,source_epoch=flat.issued.epoch,timing=timing,comparison=same1,allocation=dict(flat=flat.allocation(),geo=geo.allocation())))
    return dict(seed=seed,n=n,regime=regime,shift=shift,cue_sha=sha256(encode([(kind,q.wire())for kind,q,_ in qs])).hexdigest(),cap=cap,comparison=same,initial=initial,flat=fs,geo=gs,revisions=revisions,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
P=Path(__file__).parent
def main():
    arg=sys.argv[1]
    if arg=='fit':
        out=[]
        for x in FIT+CAL:
            y=run(*x,train=True);out.append(y);print('fit/cal',x,y['comparison'],flush=True)
        fr=[r for x in out[:len(FIT)]for r in x['flat']];cr=[r for x in out[len(FIT):]for r in x['flat']]
        # Fixed blend proposed a priori; fit draws only used to compare
        # metrics, individually calibrated on disjoint calibration data.
        policy={m:calibrate(cr,m)for m in MODES};p=dict(policy=policy,fit={m:summarize(fr,m,policy[m]['maximum'],policy[m]['margin'])for m in MODES});(P/'frozen.json').write_text(json.dumps(p,indent=2)+'\n');(P/'fit_cal.json').write_text(json.dumps(out,indent=2)+'\n');print(p,flush=True)
    else:
        i=int(arg);p=json.loads((P/'frozen.json').read_text())['policy'];x=run(*HELD[i]);x['frozen']=p;x['results']={mode:{m:summarize(x[mode],m,p[m]['maximum'],p[m]['margin'])for m in MODES}for mode in ('flat','geo')}
        assert x['results']['flat']==x['results']['geo']
        (P/('held_'+str(x['seed'])+'.json')).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');print(x['seed'],x['results'],x['comparison'],flush=True)
if __name__=='__main__':main()
