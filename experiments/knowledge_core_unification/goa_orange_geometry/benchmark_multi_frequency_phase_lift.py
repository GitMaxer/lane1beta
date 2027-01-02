"""Exact observed PAMAP2 scalar range lift; no target/future use."""
from __future__ import annotations
import argparse,json,time,tracemalloc
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from .multi_frequency_phase_lift import *
from .benchmark_external_role_geometry import COHORT_SHA,eligible_groups
from .external_role_geometry import PAMAP2_SHA,read_cohorts

PANELS=tuple(zip((310901,310907,310913,310921,310927,310933),(2,4,6,13,16,24)))
BITS=(8,12,16)
NAMES=('direct','single','commensurate','incommensurate','close_frequency','mixed_radix')
WRAPPED=('commensurate','incommensurate','close_frequency')

def summary(rows):
    if not rows:return None
    n=len(rows);return dict(n=n,mean_hull=float(np.mean([r[0]for r in rows])),
      mean_total_width=float(np.mean([r[1]for r in rows])),mean_branches=float(np.mean([r[2]for r in rows])),
      ambiguous=sum(r[2]>1 for r in rows),max_branches=max(r[2]for r in rows),empty=sum(r[2]==0 for r in rows),
      contained=sum(r[3]for r in rows),encode_ms=float(sum(r[4]for r in rows)),decode_ms=float(sum(r[5]for r in rows)))

def evaluate(values,actors,actions,omit,lo,hi,bits):
    spec=modes(bits);out={}
    for name in NAMES:
        inrows=[];ood=[];known=[];omitted=[];per={}
        for i,v in enumerate(values):
            x=Q2((F(float(v))-lo)/(hi-lo));inside=ZERO<=x<=ONE
            t=time.perf_counter()
            c=direct_encode(x,bits)if name=='direct'else encode(x,spec[name])
            en=(time.perf_counter()-t)*1e3
            if inside!=(c is not None):raise AssertionError('sender range gate')
            if not inside:
                # The range guard is external, phase-only code can impersonate support.
                if name!='direct':c=encode(x,spec[name],guard=False)
                else:continue
            t=time.perf_counter();r=direct_decode(c,bits)if name=='direct'else decode(c,spec[name]);de=(time.perf_counter()-t)*1e3
            contained=contains(r,x)
            if inside and not contained:raise AssertionError('false containment')
            hull=float(r[-1][1]-r[0][0])if r else 0.
            width=float(sum((b-a for a,b,_ in r),ZERO))
            row=(hull,width,len(r),contained,en,de)
            if inside:
                inrows.append(row);per.setdefault(str(int(actors[i])),[]).append(row)
                (omitted if actions[i]==omit else known).append(row)
            else:ood.append(row)
        out[name]=dict(in_domain=summary(inrows),known=summary(known),omitted=summary(omitted),by_actor={k:summary(v)for k,v in per.items()},
           guarded_refused=len(values)-len(inrows),unguarded_ood=summary(ood))
    return out

def combine(lanes,split,b):
    out={}
    for n in NAMES:
        rows=[l[split][str(b)][n]for l in lanes];res={}
        for key in ('in_domain','known','omitted','unguarded_ood'):
            a=[r[key]for r in rows if r[key]is not None];N=sum(r['n']for r in a)
            if N:
                res[key]={k:float(sum(r[k]*r['n']for r in a)/N)for k in ('mean_hull','mean_total_width','mean_branches')}
                res[key].update(n=N,**{k:sum(r[k]for r in a)for k in ('contained','ambiguous','empty','encode_ms','decode_ms')},max_branches=max(r['max_branches']for r in a))
            else:res[key]=None
        res['guarded_refused']=sum(r['guarded_refused']for r in rows);out[n]=res
    return out

def panel(p,groups,seed,omit):
    selected=np.random.default_rng(seed).permutation(groups)
    fit=np.isin(p.actor,selected[:3])&(p.activity!=omit)
    cal=np.isin(p.actor,selected[3:5])&(p.activity!=omit)
    held=np.isin(p.actor,selected[5:])
    lanes=[]
    for role in range(3):
        for coord in (0,3,4):
            x=p.current[:,role,coord];lo,hi=F(float(x[fit].min())),F(float(x[fit].max()))
            if hi<=lo:raise ValueError('constant FIT range')
            record=dict(role=role,coordinate=coord,range=[str(lo),str(hi)],range_binary64=[float(lo),float(hi)])
            record['cal']={str(b):evaluate(x[cal],p.actor[cal],p.activity[cal],omit,lo,hi,b)for b in BITS}
            lanes.append(record)
    frozen={str(b):min(WRAPPED,key=lambda n:combine(lanes,'cal',b)[n]['in_domain']['mean_hull'])for b in BITS}
    for l in lanes:
        x=p.current[:,l['role'],l['coordinate']];lo,hi=map(F,l['range'])
        l['held']={str(b):evaluate(x[held],p.actor[held],p.activity[held],omit,lo,hi,b)for b in BITS}
    agg={sp:{str(b):combine(lanes,sp,b)for b in BITS}for sp in ('cal','held')}
    selections={}
    for b in BITS:
        c,h=agg['cal'][str(b)],agg['held'][str(b)];best=frozen[str(b)]
        a=h[best]['in_domain']['mean_hull'];d=h['direct']['in_domain']['mean_hull'];s=h['single']['in_domain']['mean_hull'];mr=h['mixed_radix']['in_domain']['mean_hull']
        selections[str(b)]=dict(cal_selected=best,held_hull=a,single_reduction=1-a/s,mixed_hull=mr,direct_hull=d,
          gate=bool(a<=.8*s and a<=min(mr,d)+1/(1<<b)))
    return dict(seed=seed,omit=omit,fit=selected[:3].tolist(),cal=selected[3:5].tolist(),held=selected[5:].tolist(),lanes=lanes,aggregate=agg,selections=selections)

def benchmark_micro():
    rows={};xs=[Q2(F(i,97)) for i in range(0,98,3)]+[ONE]
    for b in BITS:
        rows[str(b)]={}
        for name,ch in modes(b).items():
            codes=[encode(x,ch)for x in xs]
            t=time.perf_counter();rr=[decode(c,ch)for c in codes];fast=(time.perf_counter()-t)*1e3
            t=time.perf_counter();ss=[decode_full(c,ch)for c in codes];slow=(time.perf_counter()-t)*1e3
            if rr!=ss:raise AssertionError('streaming exact union parity')
            peak=0
            for c in codes:
                tracemalloc.start();r=decode(c,ch);now,m=tracemalloc.get_traced_memory();tracemalloc.stop();peak=max(peak,m)
            rows[str(b)][name]=dict(n=len(codes),optimized_ms=fast,full_ms=slow,exact_parity=len(codes),peak_traced_single_decode_bytes=peak)
        codes=[direct_encode(x,b)for x in xs];peak=0
        for c in codes:
            tracemalloc.start();r=direct_decode(c,b);now,m=tracemalloc.get_traced_memory();tracemalloc.stop();peak=max(peak,m)
        rows[str(b)]['direct']=dict(n=len(codes),peak_traced_single_decode_bytes=peak)
    return rows

def oracle_audit(p,groups):
    n=0;t=time.perf_counter()
    for seed,omit in PANELS:
        sel=np.random.default_rng(seed).permutation(groups)
        fit=np.isin(p.actor,sel[:3])&(p.activity!=omit);held=np.isin(p.actor,sel[5:])
        for role in range(3):
            for coord in (0,3,4):
                x=p.current[:,role,coord];lo,hi=F(float(x[fit].min())),F(float(x[fit].max()))
                v=next(v for v in x[held] if float(lo)<=v<=float(hi))
                qv=Q2((F(float(v))-lo)/(hi-lo))
                for b in BITS:
                    for ch in modes(b).values():
                        c=encode(qv,ch)
                        if decode(c,ch)!=decode_full(c,ch):raise AssertionError('real exhaustive parity')
                        n+=1
    return dict(real_streaming_exhaustive_parity=n,wall_seconds=time.perf_counter()-t)

def main():
    a=argparse.ArgumentParser();a.add_argument('--cohort');a.add_argument('--out',required=True);a.add_argument('--panel',type=int);a.add_argument('--micro-only',action='store_true');a.add_argument('--oracle-audit',action='store_true');args=a.parse_args()
    if args.micro_only:
        Path(args.out).write_text(json.dumps(benchmark_micro(),indent=2));return
    if not args.cohort:a.error('--cohort required for real panels')
    p=read_cohorts(args.cohort,COHORT_SHA)['pamap2'];groups,_=eligible_groups(p)
    if args.oracle_audit:
        Path(args.out).write_text(json.dumps(oracle_audit(p,groups),indent=2));return
    panels=[]
    for i,(seed,omit)in enumerate(PANELS):
        if args.panel is not None and i!=args.panel:continue
        start=time.perf_counter();r=panel(p,groups,seed,omit);r['wall_seconds']=time.perf_counter()-start;panels.append(r)
        Path(args.out).write_text(json.dumps(dict(source=PAMAP2_SHA,cohort=COHORT_SHA,range_bytes=16,panels=panels),indent=2))
        print(i,r['wall_seconds'],r['selections'],flush=True)
if __name__=='__main__':main()
