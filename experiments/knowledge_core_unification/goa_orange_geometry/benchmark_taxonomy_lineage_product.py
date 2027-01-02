"""True positive weighted H×E product distance on same mixed prefix codes."""
from pathlib import Path
from dataclasses import dataclass
import argparse,hashlib,json,time
import numpy as np
from .taxonomy_lineage_geometry import LineageGeometry,META_WIDTH,pair_arrays,rank_steps
from .benchmark_taxonomy_lineage_geometry import load,split_lineages,sampled_inventory,eval_pairs,eval_retr

@dataclass(frozen=True)
class ProductChart:
    base:LineageGeometry

    def __post_init__(self):
        if self.base.mode!='mixed_rotor_slots' or not 0<self.base.metadata[0] or not 0<self.base.metadata[1] or not np.isclose(self.base.metadata[:2].sum(),1.) or not self.base.metadata[9]>0:raise ValueError('invalid positive product metric')

    @property
    def state_digest(self):return hashlib.sha256(b'GEO11:product-geodesic:v1\0'+self.base.state_digest.encode()).hexdigest()

    def encode_many(self,prefixes):return self.base.encode_many(prefixes)

    def score_distance(self,left,right):
        f=self.base.raw_factors(left,right);return self.base.metadata[9]*np.sqrt(self.base.metadata[0]*f[:,0]**2+self.base.metadata[1]*f[:,1])


def fit_product(fit,variant,width,seed):
    m=np.ones(META_WIDTH);m[:2]=.5;base=LineageGeometry('mixed_rotor_slots',variant,width,seed,m,fit.sha);a,b=pair_arrays(base,fit.pairs);raw=base.raw_factors(a,b);y=fit.target
    # Positive weights only; optimize actual rank-step RMSE on FIT. Scalar
    # closed form per ratio. CAL chooses radial scale, same three variants.
    candidates=[]
    for lam in np.arange(1,100)/100.:
        x=np.sqrt(lam*raw[:,0]**2+(1-lam)*raw[:,1]);scale=float(x@y)/max(float(x@x),1e-16);loss=float(np.mean((scale*x-y)**2));candidates.append((loss,float(lam),scale))
    _,lam,scale=min(candidates);m[0]=lam;m[1]=1-lam;m[9]=scale
    return ProductChart(LineageGeometry('mixed_rotor_slots',variant,width,seed,m,fit.sha))


def run(ar_path,bac_path,result_path):
    d=json.loads(result_path.read_text())
    if d['quick']:raise ValueError('full primary results required')
    ar=load(ar_path,'ar53');bac=load(bac_path,'bac120')
    if ar.summary!=d['ar53'] or bac.summary!=d['bac120']:raise ValueError('source replay mismatch')
    rng=np.random.default_rng(110947);ids=rng.choice(len(bac.lineages),min(12000,len(bac.lineages)),replace=False);ext=sampled_inventory(tuple(bac.lineages[int(i)] for i in ids),bac.source_sha,5,110947)
    if ext.sha!=d['external_inventory_sha256']:raise ValueError('external replay mismatch')
    rows=[]
    for p in d['panels']:
        t=time.perf_counter();seed=p['seed'];depth=p['group_depth'];width=p['width'];ss=split_lineages(ar.lineages,depth,seed);fit,cal,held=[sampled_inventory(x,ar.source_sha,depth,seed+depth*701+j*19) for j,x in enumerate(ss)]
        if (fit.sha,cal.sha,held.sha)!=(p['fit_sha256'],p['cal_sha256'],p['held_sha256']):raise ValueError('inventory replay mismatch')
        vv=[]
        for variant in (.5,.9,1.3):
            c=fit_product(fit,variant,width,seed);s,e,m=eval_pairs(c,cal);vv.append((s['rmse'],c,s,e,m))
        _,c,cs,ce,cm=min(vv,key=lambda x:x[0]);hs,he,hm=eval_pairs(c,held);hr,hre,hrm=eval_retr(c,held);es,ee,em=eval_pairs(c,ext);er,ere,erm=eval_retr(c,ext)
        g=p['cal_geometry_selected'];e=p['cal_control_selected'];rows.append(dict(seed=seed,group_depth=depth,width=width,fit_sha256=fit.sha,held_sha256=held.sha,variant=c.base.variant,metadata=c.base.metadata.tolist(),state_sha256=c.state_digest,cal_pair=cs,held_pair=hs,held_retrieval=hr,external_pair=es,external_retrieval=er,held_score_ms=hm,external_score_ms=em,cal_advantage=cs['rmse']<.98*p['rows'][e]['cal_pair']['rmse'],cal_control_mode=e,cal_geometry_mode=g,control_held_pair=p['rows'][e]['held_pair'],control_held_retrieval=p['rows'][e]['held_retrieval'],control_external_pair=p['external_rows'][e]['pair'],control_external_retrieval=p['external_rows'][e]['retrieval'],geometry_held_pair=p['rows'][g]['held_pair'],geometry_external_pair=p['external_rows'][g]['pair'],all_cal=[dict(variant=x[1].base.variant,rmse=x[0]) for x in vv],code_numeric_bytes=c.base.code_numeric_bytes,metadata_numeric_bytes=c.base.metadata_numeric_bytes))
        print(f'{seed} {depth} {width} {time.perf_counter()-t:.1f}s',flush=True)
    summary={}
    for depth,width in sorted({(x['group_depth'],x['width']) for x in rows}):
        rr=[x for x in rows if (x['group_depth'],x['width'])==(depth,width)];summary[f'{depth}/{width}D']=dict(panels=len(rr),cal_advantage=sum(x['cal_advantage'] for x in rr),held_wins=sum(x['held_pair']['rmse']<x['control_held_pair']['rmse'] for x in rr),external_wins=sum(x['external_pair']['rmse']<x['control_external_pair']['rmse'] for x in rr),held_rmse=float(np.mean([x['held_pair']['rmse'] for x in rr])),control_held_rmse=float(np.mean([x['control_held_pair']['rmse'] for x in rr])),geometry_held_rmse=float(np.mean([x['geometry_held_pair']['rmse'] for x in rr])),external_rmse=float(np.mean([x['external_pair']['rmse'] for x in rr])),control_external_rmse=float(np.mean([x['control_external_pair']['rmse'] for x in rr])),geometry_external_rmse=float(np.mean([x['geometry_external_pair']['rmse'] for x in rr])),held_ancestor_top1=sum(x['held_retrieval']['top1'] for x in rr),control_held_ancestor_top1=sum(x['control_held_retrieval']['top1'] for x in rr),external_ancestor_top1=sum(x['external_retrieval']['top1'] for x in rr),control_external_ancestor_top1=sum(x['control_external_retrieval']['top1'] for x in rr))
    return dict(scope='Proper positive weighted product geodesic, fixed direct GTDB prefix codes, secondary predeclared diagnostic, no promotion or HKB/native/graph claim.',ar53=ar.source_sha,bac120=bac.source_sha,panels=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--bacteria',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO11_PRODUCT_RESULTS.json'));a=p.parse_args();d=run(a.archaea,a.bacteria,a.results);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
