import argparse,json,collections
from pathlib import Path
import torch
from restricted import restricted_fit
def run(r):
    f=r['calibration'];ids=f['ids'];train=[x for q in f['train'] for x in q['rows'] if x['fresh']]
    x=torch.tensor([q['feature'] for q in train]);y=torch.tensor([q['target'] for q in train]);full,subset=restricted_fit(x,y,ids,50257)
    w=torch.tensor(f['new_weights']).reshape(len(full),len(ids))
    assert torch.allclose(subset,w,atol=2e-6,rtol=2e-6)
    d=[];positive=[]
    for q in r['queries']:
        p=q['distributions'][0];read=torch.tensor(p['read'])
        old=read@subset;new=read@full
        native=p['top'];unsupported=[(t,v) for t,v in native if t not in ids];assert unsupported
        max_id,max_v=max(unsupported,key=lambda z:z[1])
        old_id=ids[int(old.argmax())] if float(old.max())>max_v else max_id
        new_id=ids[int(new.argmax())] if float(new.max())>max_v else max_id
        assert p['decision_argmax']==old_id,(r['seed'],q['i'],q['arm'],p['decision_argmax'],old_id)
        delta=new-old;assert float(delta.max()-delta.min())<2e-5
        rec=dict(i=q['i'],arm=q['arm'],target=q['target'],variant=q['variant'],old_id=old_id,new_id=new_id,old=old.tolist(),new=new.tolist(),max_other=max_v,other_id=max_id,delta=delta.tolist())
        d.append(rec)
    return dict(seed=r['seed'],rows=d,common_delta_norm=float((full-subset).norm()),subset_match=float((subset-w).abs().max()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(json.loads(p.read_text())['result']) for p in a.paths]
    a.out.write_text(json.dumps(dict(runs=runs),indent=2)+'\n')
