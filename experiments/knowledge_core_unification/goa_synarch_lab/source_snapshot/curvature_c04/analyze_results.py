"""World-level paired comparisons and storage/work accounting."""
import json
from pathlib import Path
import numpy as np
from statistics import median
def paired(worlds,a,b,k):
    d=np.asarray([w['visible']['scores'][a][k]-w['visible']['scores'][b][k]for w in worlds])
    rng=np.random.default_rng(2027010257)
    return dict(mean=float(d.mean()),wins=int((d>1e-10).sum()),ties=int((np.abs(d)<=1e-10).sum()),
                worlds=len(d),bootstrap_world_95ci=np.quantile(d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1),[.025,.975]).tolist(),values=d.tolist())
def analyze(path):
    r=json.loads(Path(path).read_text());out={}
    for f in ('tree','cycle','mixed'):
        ws=[w for w in r['held']if w['family']==f];a='HC'if f=='mixed'else'H'if f=='tree'else'C';b='EE'if f=='mixed'else'E'
        contrasts={}
        for k in ('top5','top1','distance_rmse'):
            contrasts[a+'_minus_'+b+'_'+k]=paired(ws,a,b,k)
            contrasts['validation_minus_topology_'+k]=paired(ws,'validation_selected','topology',k)
            contrasts['validation_minus_global_'+k]=paired(ws,'validation_selected','global_fit_best',k)
        if f=='mixed':
            for k in ('top5','top1','distance_rmse'):
                contrasts['HC_minus_CC_'+k]=paired(ws,'HC','CC',k)
        stress=[]
        for j in range(len(ws[0]['summary']['factors'])):
            fs=[w['summary']['factors'][j]for w in ws]
            stress.append({m:{k:float(np.mean([x['models'][m][k]for x in fs]))for k in ('held_rmse','val_rmse','fit_ms')}for m in ('E','H','S','C')})
        storage=ws[0]['summary']['storage'].copy()
        factors=ws[0]['summary']['factors'];storage['exact_factor_csr_and_mapping_bytes']=sum((z['setup']['nodes']+1)*4+2*z['setup']['edges']*4 for z in factors)+storage['factor_mapping_bytes']
        storage['exact_factor_table_and_mapping_bytes']=storage['exact_factor_table_int16_bytes']+storage['factor_mapping_bytes']
        fit_cost={m:sum(z['models'][m]['pair_updates']for w in ws for z in w['summary']['factors'])for m in ('E','H','S','C')}
        fit_ms=sum(z['models'][m]['fit_ms']for w in ws for z in w['summary']['factors']for m in ('E','H','S','C'))
        link=r['summary'][f]['withheld'];gb=r['fit']['link_graph_best'];mb=r['fit']['link_geometry_best']
        out[f]=dict(contrasts=contrasts,stress=stress,storage=storage,fit_pair_updates=fit_cost,
           all_metric_fit_ms=fit_ms,fit_selected_graph_mrr=link[gb]['mrr'],fit_selected_geometry_mrr=link[mb]['mrr'],
           validation_selected_link_mrr=float(np.mean([w['withheld']['scores'][w['withheld']['selected']]['mrr']for w in ws])),
           exact_work=r['summary'][f]['exact_work'],geometry_work=r['summary'][f]['geometry_work'])
    return out
if __name__=='__main__':
    r={p:analyze(p)for p in ('result.json','scale.json')}
    Path('analysis.json').write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    for p,o in r.items():
        print(p)
        for f,v in o.items():
            print(f,'contrasts',[(k,round(x['mean'],5),x['wins'],[round(z,5)for z in x['bootstrap_world_95ci']])for k,x in v['contrasts'].items()if 'top5' in k])
            print('stress', [{m:round(z['held_rmse'],5)for m,z in x.items()}for x in v['stress']])
            print('storage',v['storage'],'exact',v['exact_work'],'geometry',v['geometry_work'],'fit',v['fit_pair_updates'],round(v['all_metric_fit_ms'],2))
