"""Owner-free full-vocab fixture stress; no organism/teacher/acquisition claim."""
import json, time, torch
from temporal_dose_v18 import match_slot, tensha
from ziwago.cortex.spiking_language import _update_projector

def run():
    torch.set_num_threads(1); out=[]
    for seed in (8101,8117,8147):
        torch.manual_seed(seed)
        for n in (16,64):
            for sd in (.02,1.0):
                w=torch.randn(n,50257,dtype=torch.float32)*sd
                read=torch.randn(n,dtype=torch.float32)/n**.5
                p=torch.softmax(torch.randn(50257,dtype=torch.float32),dim=0)
                err=-p;err[(seed+n)%50256]+=1.; gain=.04
                stock=w.clone();_,stock_dose=_update_projector(stock,read,err,gain,optimizer='sgd',weight_decay=0.)
                target=.65*stock_dose; candidates=[]
                for name,direction in (('native',err),('equal_norm_shift',err.roll(137))):
                    begin=time.monotonic(); start=tensha(w);a=match_slot(w,read,direction,gain,target)
                    post=w.clone();_,actual=_update_projector(post,read*a['scale'],direction,gain,optimizer='sgd',weight_decay=0.)
                    assert start==tensha(w)==a['certificate']['before'] and actual==a['actual']
                    assert tensha(post)==a['certificate']['expected_after']
                    assert a['qualified'] and a['actual']<=target and 0<=a['scale']<=1
                    candidates.append(dict(name=name,scale=a['scale'],actual=actual,target=target,underfill=a['underfill'],
                                           evaluations=a['evaluations'],certificate=a['certificate'],wall_seconds=time.monotonic()-begin))
                assert candidates[0]['certificate']['expected_after']!=candidates[1]['certificate']['expected_after']
                out.append(dict(seed=seed,shape=list(w.shape),weight_sd=sd,stock_dose=stock_dose,candidates=candidates,
                                spread=abs(candidates[0]['actual']-candidates[1]['actual'])))
    return dict(pairs=len(out),qualified=sum(c['actual']<=c['target'] for r in out for c in r['candidates']),
                exact_native_fixture_certificates=sum(len(r['candidates']) for r in out),
                max_actual_spread=max(r['spread'] for r in out),max_underfill=max(c['underfill'] for r in out for c in r['candidates']),
                max_probes=max(c['evaluations'] for r in out for c in r['candidates']), rows=out,native_owner=False,native_activation=False)
if __name__=='__main__':print(json.dumps(run(),indent=2,allow_nan=False))
