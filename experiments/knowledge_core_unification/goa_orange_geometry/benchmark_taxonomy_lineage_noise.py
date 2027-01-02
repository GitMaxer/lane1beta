"""Frozen selected-chart stress on continuous code coordinates only."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from .benchmark_taxonomy_lineage_geometry import load,split_lineages,sampled_inventory,eval_pairs,eval_retr
from .taxonomy_lineage_geometry import LineageGeometry

NOISE=(0.,.01,.05,.1)


class NoiseChart:
    def __init__(self,model,fraction):self.model=model;self.fraction=fraction

    def encode_many(self,prefixes):
        x=self.model.encode_many(prefixes)
        if self.fraction==0:return x
        for i,p in enumerate(prefixes):
            h=hashlib.sha256(b'GEO11:code-noise:v1\0'+str(self.model.seed).encode()+b'\0'+';'.join(p).encode()).digest();rng=np.random.default_rng(int.from_bytes(h[:8],'little'));v=rng.normal(size=x.shape[1]);v/=np.linalg.norm(v);x[i]+=self.fraction*np.linalg.norm(x[i])*v
        return x

    def score_distance(self,left,right):return self.model.score_distance(left,right)


def run(path,results_path):
    d=json.loads(results_path.read_text())
    if d['quick']:raise ValueError('full primary results required')
    ar=load(path,'ar53')
    if ar.summary!=d['ar53']:raise ValueError('source replay mismatch')
    rows=[]
    for p in d['panels']:
        t=time.perf_counter();seed=p['seed'];depth=p['group_depth'];width=p['width'];ss=split_lineages(ar.lineages,depth,seed);fit,cal,held=[sampled_inventory(x,ar.source_sha,depth,seed+depth*701+j*19) for j,x in enumerate(ss)]
        if (fit.sha,cal.sha,held.sha)!=(p['fit_sha256'],p['cal_sha256'],p['held_sha256']):raise ValueError('direct inventory replay mismatch')
        rr={}
        for family,k in (('geometry','cal_geometry_selected'),('control','cal_control_selected')):
            mode=p[k];a=p['rows'][mode];m=LineageGeometry(mode,a['variant'],width,seed,np.asarray(a['metadata']),fit.sha)
            if m.state_digest!=a['state_sha256']:raise ValueError('frozen chart state replay mismatch')
            rr[family]=dict(mode=mode,state_sha256=m.state_digest,noise={})
            for f in NOISE:
                c=NoiseChart(m,f)
                try:
                    ps,pe,pm=eval_pairs(c,held);rs,re,rm=eval_retr(c,held);rr[family]['noise'][str(f)]=dict(pair=ps,retrieval=rs,encode_ms=pe,score_ms=pm,retrieval_encode_ms=re,retrieval_score_ms=rm,refused=False)
                    if f==0 and (ps!=a['held_pair'] or rs!=a['held_retrieval']):raise ValueError('zero-noise exact evaluation replay mismatch')
                except ValueError as ex:
                    if f==0 or 'radial range' not in str(ex):raise
                    rr[family]['noise'][str(f)]=dict(refused=True,reason=str(ex))
        rows.append(dict(seed=seed,group_depth=depth,width=width,fit_sha256=fit.sha,held_sha256=held.sha,rows=rr));print(f'{seed} {depth} {width} {time.perf_counter()-t:.1f}s',flush=True)
    summary={}
    for depth,width in sorted({(x['group_depth'],x['width']) for x in rows}):
        pp=[x for x in rows if (x['group_depth'],x['width'])==(depth,width)];a={}
        for family in ('geometry','control'):
            a[family]={}
            for f in NOISE:
                r=[x['rows'][family]['noise'][str(f)] for x in pp];valid=[y for y in r if not y['refused']];a[family][str(f)]=dict(panels=len(r),refused=sum(y['refused'] for y in r),mean_rmse=float(np.mean([y['pair']['rmse'] for y in valid])) if valid else None,ancestor_top1=sum(y['retrieval']['top1'] for y in valid),ancestor_count=sum(y['retrieval']['count'] for y in valid))
        summary[f'{depth}/{width}D']=a
    return dict(scope='Detached deterministic relative L2 noise on fixed continuous supplied-prefix codes, no source changes, no HKB/native, no retuning or promotion.',source_sha256=ar.source_sha,panels=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO11_NOISE_RESULTS.json'));a=p.parse_args();d=run(a.archaea,a.results);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
