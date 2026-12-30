import argparse,json,hashlib
from pathlib import Path
import torch
from nested_width_binding import init,binding,generator
from native_flat_scope import require,t_sha
from native_identity_map import identity_mask
def main(root,out):
 actual=[];pins=[]
 for f in ('HDC22_NATIVE_8921.json','HDC22_NATIVE_9081.json','HDC205_NATIVE_9081.json'):
    raw=(root/f).read_bytes();x=json.loads(raw)
    require(x['status']=='complete' and x['root_restored'],'terminal actual root')
    for s in x['A']+x['AH']:
        r=x['A_evaluations']['A6'][s]['rows'][0];m=x['A_map_receipts'][s];v=torch.tensor(r['feature'],dtype=torch.float32)
        require(r['eventful'] and r['position']==0 and t_sha(v)==r['feature_sha'] and m['admitted']>0,'actual first row')
        mask=identity_mask(516,m['role'],m['literal_context'],m['operation'],m['applied_identity'],'identity_context').float()
        require(t_sha(mask)==m['mask_sha'],'mask pin')
        actual.append((v*mask)[:128])
    pins.append(dict(path=f,sha=hashlib.sha256(raw).hexdigest(),n=len(x['A']+x['AH'])))
 a=torch.stack(actual);rows=[]
 for seed in (23901,23903,23907,23909):
    rnd=torch.randn((32,128),generator=generator(seed,'input'));rnd=rnd/rnd.norm(dim=1,keepdim=True);x=torch.cat((rnd,a))
    base,t=init(128,seed);prev=base
    for width in (256,512,1024,2048):
        e,u=init(width,seed);pair=e.reshape(-1,2,128,256).sum(1);stock=torch.randn(e.shape,generator=generator(seed,f'stock-{width}'))/width**.5
        er=float((e.sum(0)-base.sum(0)).abs().max());pe=float((pair-prev).abs().max())
        require(torch.equal(t,u),'temporal stream exact')
        corr=torch.corrcoef(torch.stack((e[0].flatten(),e[1].flatten())))[0,1]
        r=dict(seed=seed,width=width,pair_max=pe,aggregate_max=er,var_times_width=float(e.var())*width,sibling_correlation=float(corr),modes={})
        for m in ('square','absolute','linear','signed_square'):
            ref=binding(x,base,m);delta=(binding(x,e,m)-ref).norm(dim=1);sh=(binding(x,stock,m)-ref).norm(dim=1)
            r['modes'][m]=dict(random_max=float(delta[:32].max()),actual_max=float(delta[32:].max()),stock_actual_median=float(sh[32:].median()),pass_all=bool((delta<=2e-6).all()))
        rows.append(r);prev=e
 out.write_text(json.dumps(dict(status='complete',pins=pins,actual_rows=len(a),rows=rows,no_owner=True),indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();torch.set_num_threads(1);main(a.root,a.out)
