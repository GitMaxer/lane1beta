"""GEO29 exact convex cells vs equal logical G73/G69 geometry."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from .adaptive_simplex_partition import (fit_codebook,encode,decode,PreparedBounds,triangle_cells,diameter2)

PANELS=tuple(zip((290901,290907,290913,290921,290927,290933),(2,4,5,7,9,10)))
BUDGETS=(54,108,216)
MODES=('box','triangle_stock','triangle_exact','binary_fixed','learned1','learned3')
CONTROLS=('box','triangle_stock','triangle_exact','binary_fixed')
PINS={
'benchmark_mhealth_context':'23178bfc1e113619f1dd0f0224e7e65ce788c487d50ac56b8ef7b2dda1cfa21d',
'benchmark_observed_facet_bounds':'e4341239749c3414285a7467a2888bd93153787d49ce7d0aa10aca2e83d3f4e8',
'triangular_facet_geometry':'2952dadbee32e60ba4dbeffd45d9bce61a38e9a0ac8b7c4a182a3e130203dca1',
'interval_facet_geometry':'37069677dda38a21a603f59a011124962bed362ba731ff4023a9a54589ef452b',
'mixed_geometry':'3d37fb26d83a140dda0d5b15d84660d0e7a13489d1392a00775aa3b41abae94f',
'region':'94d3fb12034bb01677ab6c3da2990fefc08a78b2a118aa99fd5fd19323f405de',
'cross_space':'d5eacddf24a9b6471c89b2ef5966e9b78c6dd783fddf350d33e21df98766b1cf'
}


def dependencies():
    from ..goa_orange_integration import benchmark_mhealth_context as g,benchmark_observed_facet_bounds as s,triangular_facet_geometry as tri,interval_facet_geometry as box,mixed_geometry as mix,region as reg
    from ..goa_orange import cross_space as cs
    dd=dict(benchmark_mhealth_context=g,benchmark_observed_facet_bounds=s,triangular_facet_geometry=tri,interval_facet_geometry=box,mixed_geometry=mix,region=reg,cross_space=cs)
    for k,v in dd.items():
        if hashlib.sha256(Path(v.__file__).read_bytes()).hexdigest()!=PINS[k]:raise ValueError("pinned root geometry dependency changed: "+k)
    return g,s,tri,box,mix,reg,cs


def new_row(bits):
    return dict(n=0,outside=0,inside=0,unknown=0,false=0,truth_outside=0,truth_inside=0,truth_unknown=0,bits=bits,omitted_rows=0,omitted_decided=0,encode_ms=0.,bounds_ms=0.,query_setup_ms=0.,cell_diameter2_sum=0.,cell_vertices_sum=0.,polygon_rows=0,by_actor={})


def update(row,d,t,actor,om,enc_ms,bound_ms,cells):
    if d.state not in (-1,0,1)or d.logical_bits!=row['bits']:raise AssertionError("equal payload and tri-state")
    if d.state!=0 and d.state!=t:
        row['false']+=1
        raise AssertionError(f'false strict decision {d.state} vs {t}')
    row['n']+=1;row['outside']+=int(d.state==-1);row['inside']+=int(d.state==1);row['unknown']+=int(d.state==0)
    row['truth_outside']+=int(t==-1);row['truth_inside']+=int(t==1);row['truth_unknown']+=int(t==0)
    row['omitted_rows']+=int(om);row['omitted_decided']+=int(om and d.state!=0)
    row['encode_ms']+=enc_ms;row['bounds_ms']+=bound_ms
    if cells is not None:
        row['cell_diameter2_sum']+=float(np.mean([float(diameter2(p))for p in cells]));row['cell_vertices_sum']+=float(np.mean([len(p)for p in cells]));row['polygon_rows']+=1
    a=row['by_actor'].setdefault(str(actor),dict(n=0,decided=0));a['n']+=1;a['decided']+=int(d.state!=0)


def partition(z,actor,activity,people,omitted,seed,books,deps,is_cal):
    g,s,tri,box,mix,reg,cs=deps;summary={f'{b}/{m}':new_row(b)for b in BUDGETS for m in MODES}
    for person in people:
        ids=np.flatnonzero((actor==person)&((activity!=omitted)if is_cal else True));rng=np.random.default_rng(seed+int(person)*101+(17 if is_cal else 29))
        for trial in range(2):
            qid,*rest=rng.choice(ids,17,replace=False);cid=rest[:12];anchor=rest[12:];q=z[qid];c=z[anchor[:2]]
            radii=np.sum((c-q)**2,axis=(1,2))+.01
            qx=(q@cs._SIMPLEX).ravel();raw=(z[anchor[2:]]@cs._SIMPLEX).reshape(2,-1)-qx
            A=raw/np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-8)
            ac=A@qx;width=np.maximum(.02,.2*np.linalg.norm(raw,axis=1))
            region=reg.Region('external-accelerometer-chart',A,ac-width,ac+width,(reg.SourcePin('MHEALTH',g.SOURCE_SHA),))
            setup_start=time.perf_counter();prep=PreparedBounds(region.a,region.lo,region.hi,c,radii,cs._SIMPLEX);setup_ms=(time.perf_counter()-setup_start)*1e3
            for b in BUDGETS:
                for mode in ('triangle_exact','binary_fixed','learned1','learned3'):summary[f'{b}/{mode}']['query_setup_ms']+=setup_ms
            relevance=np.linalg.norm(A.reshape(2,9,2),axis=-1).sum(0)+np.linalg.norm(c-q[None],axis=-1).sum(0)
            rank=np.argsort(-relevance,kind='stable')
            for i in cid:
                v=z[i];truth=mix.mixed_membership(region,c,radii,v,mode='independent').state;om=bool(activity[i]==omitted)
                for b in BUDGETS:
                    for m in MODES:
                        cells=None;st=time.perf_counter()
                        if m=='box':
                            k=box.allocation(9,b,rank,strategy='uniform');env=box.quantized_envelope(v,k)
                            t=time.perf_counter();d=box.envelope_membership(region,c,radii,env)
                        elif m in ('triangle_stock','triangle_exact'):
                            k=tri.triangle_allocation(9,b,rank);env=tri.triangular_envelope(v,k,engine="vectorized")
                            if m=='triangle_exact':cells=triangle_cells(env.vertices)
                            t=time.perf_counter()
                            d=tri.triangle_membership(region,c,radii,env)if m=='triangle_stock'else prep.evaluate(cells,env.logical_bits)
                        else:
                            book=books[m];env=encode(v,np.full(9,b//9,dtype=int),book);cells=decode(env,book)
                            t=time.perf_counter();d=prep.evaluate(cells,env.logical_bits)
                        et=time.perf_counter()
                        update(summary[f'{b}/{m}'],d,truth,int(person),om,(t-st)*1e3,(et-t)*1e3,cells)
    return summary


def rate(row):return (row['outside']+row['inside'])/row['n']


def compare(cal,held,b):
    control=max(CONTROLS,key=lambda m:(rate(cal[f'{b}/{m}']),m))
    def gain(table):
        p=table[f'{b}/learned3'];q=table[f'{b}/{control}']
        return dict(gain=rate(p)-rate(q),actors_improved=sum(p['by_actor'][a]['decided']/p['by_actor'][a]['n']>q['by_actor'][a]['decided']/q['by_actor'][a]['n']+1e-12 for a in q['by_actor']))
    c=gain(cal);h=gain(held);cp=c['gain']>=.03 and c['actors_improved']==2;hp=h['gain']>=.03 and h['actors_improved']>=2
    return dict(control=control,cal=c,held=h,cal_promotes=cp,held_gate=hp,joint=cp and hp)


def panel(records,seed,omit,deps):
    g,s,*_=deps;actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records])
    people=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,people[:5])&(activity!=omit)
    mu=data[F].mean(0);sd=np.maximum(data[F].std(0),1e-8);z=s.simplex(data,mu,sd)
    books={};metadata={}
    for mode,d in (('binary_fixed',0),('learned1',1),('learned3',3)):
        st=time.perf_counter();book=fit_codebook(z[F],d);books[mode]=book
        metadata[mode]=dict(learned_depth=d,canonical_bytes=book.nbytes,digest=book.digest,digest_bytes=32,learned_nodes=book.learned_count,fit_ms=(time.perf_counter()-st)*1e3,canonical_hex=book.encoded.hex(),amortized_bits_per_source_slot=(book.nbytes+32)*8/len(records),cold_extra_bits_per_12_candidate_query=(book.nbytes+32)*8)
    cal=partition(z,actor,activity,people[5:7],omit,seed,books,deps,True)
    held=partition(z,actor,activity,people[7:],omit,seed,books,deps,False)
    return dict(seed=seed,omitted_activity=omit,fit_groups=people[:5].tolist(),cal_groups=people[5:7].tolist(),held_groups=people[7:].tolist(),fit_rows=int(F.sum()),metadata=metadata,cal=cal,held=held,compare={str(b):compare(cal,held,b)for b in BUDGETS})


def summary(panels):
    out={}
    for b in BUDGETS:
        modes={}
        for m in MODES:
            rr=[p['held'][f'{b}/{m}']for p in panels]
            n=sum(r['n']for r in rr);poly=sum(r['polygon_rows']for r in rr)
            modes[m]=dict(rows=n,outside=sum(r['outside']for r in rr),inside=sum(r['inside']for r in rr),unknown=sum(r['unknown']for r in rr),false=sum(r['false']for r in rr),
                          rate=sum(r['inside']+r['outside']for r in rr)/n,omitted_rows=sum(r['omitted_rows']for r in rr),omitted_decided=sum(r['omitted_decided']for r in rr),
                          encode_ms_per_candidate=sum(r['encode_ms']for r in rr)/n,bounds_ms_per_candidate=sum(r['bounds_ms']for r in rr)/n,query_setup_ms_per_candidate=sum(r['query_setup_ms']for r in rr)/n,
                          mean_cell_diameter2=sum(r['cell_diameter2_sum']for r in rr)/poly if poly else None,mean_vertices=sum(r['cell_vertices_sum']for r in rr)/poly if poly else None)
        gg=[p['compare'][str(b)]for p in panels]
        out[str(b)]=dict(modes=modes,cal_promotes=sum(v['cal_promotes']for v in gg),held_gates=sum(v['held_gate']for v in gg),joint=sum(v['joint']for v in gg),controls=[v['control']for v in gg],
                        mean_independent_control_rate=float(np.mean([rate(p['held'][f'{b}/{p["compare"][str(b)]["control"]}'])for p in panels])))
    return dict(panels=len(panels),budgets=out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mhealth',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--resume',type=Path);parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO29_ADAPTIVE_SIMPLEX_RESULTS.json'));ar=parser.parse_args()
    deps=dependencies();records=deps[0].load(ar.mhealth);rows=[]
    selected=PANELS[:1]if ar.quick else PANELS
    if ar.resume:
        prior=json.loads(ar.resume.read_text())
        if prior['mhealth_archive_sha256']!=deps[0].SOURCE_SHA or prior['source_windows']!=len(records)or prior['root_dependency_sha256']!=PINS:raise ValueError("foreign resume inventory")
        rows=prior['panels']
        if len(rows)>len(selected)or [(v['seed'],v['omitted_activity'])for v in rows]!=list(selected[:len(rows)]):raise ValueError("resume panel sequence")
        if any(v['false']for p in rows for part in ('cal','held')for v in p[part].values()):raise ValueError("cannot resume failed strict parity")
    def checkpoint():
        obj=dict(scope='FIT-only convex simplex partition, exact geometric bounds over unknown cells; no guessed point/source authority/native/HKB, benign physical descriptor proxy.',mhealth_archive_sha256=deps[0].SOURCE_SHA,source_windows=len(records),root_dependency_sha256=PINS,quick=ar.quick,complete=len(rows)==len(selected),panels=rows,summary=summary(rows))
        tmp=ar.output.with_name(ar.output.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(ar.output)
    for seed,omit in selected[len(rows):]:
        p=panel(records,seed,omit,deps);rows.append(p);checkpoint();print(seed,omit,p['compare']['108'],flush=True)
    checkpoint()

if __name__=='__main__':main()
