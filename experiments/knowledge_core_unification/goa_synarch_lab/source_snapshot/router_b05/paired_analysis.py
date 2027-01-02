"""Post-campaign matched admission comparisons, evaluation only."""
import json
from pathlib import Path
import numpy as np
def intersection(r,a,b):
    tot=dict(queries=0,requests_per_arm=0,base_correct=0,a_correct=0,b_correct=0)
    d=[]
    for seed,x in r[a]['worlds'].items():
        y=r[b]['worlds'][seed];u=x['per_query'];v=y['per_query']
        assert u['base_correct']==v['base_correct']
        m=np.asarray(u['eligible'],bool)&np.asarray(v['eligible'],bool);n=int(m.sum())
        ac=int(np.sum(np.asarray(u['policy_correct']['sequential'])[m]));bc=int(np.sum(np.asarray(v['policy_correct']['sequential'])[m]))
        base=int(np.sum(np.asarray(u['base_correct'])[m]))
        tot['queries']+=n;tot['requests_per_arm']+=4*n;tot['base_correct']+=base;tot['a_correct']+=ac;tot['b_correct']+=bc
        if n:d.append((ac-bc)/n)
    for k in ('base','a','b'):tot[k+'_accuracy']=tot[k+'_correct']/max(1,tot['queries'])
    v=np.asarray(d);rng=np.random.default_rng(83273)
    tot.update(a=a,b=b,worlds_with_overlap=len(d),
        mean_world_delta=float(v.mean())if len(v)else None,
        bootstrap_world_95ci=np.quantile(v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1),[.025,.975]).tolist()if len(v)else [])
    return tot

def indistinguishable(r):
    tot=dict(worlds=0,queries=0,identical_action_hash_worlds=0,identical_observation_hash_worlds=0,
        current_correct_then_wrong=0,current_wrong_then_correct=0,
        changed_proposals_current_correct_then_wrong=0)
    for s,a in r['current_independent']['worlds'].items():
        b=r['stale_channel_indistinguishable']['worlds'][s];u=a['per_query'];v=b['per_query']
        assert a['action_hashes']==b['action_hashes'] and a['observation_hashes']==b['observation_hashes']
        uc=np.asarray(u['policy_correct']['sequential'],bool);vc=np.asarray(v['policy_correct']['sequential'],bool)
        ch=np.asarray(u['policy_changed']['sequential'],bool);assert u['policy_changed']==v['policy_changed']
        tot['worlds']+=1;tot['queries']+=len(uc);tot['identical_action_hash_worlds']+=1;tot['identical_observation_hash_worlds']+=1
        tot['current_correct_then_wrong']+=int((uc&~vc).sum());tot['current_wrong_then_correct']+=int((~uc&vc).sum())
        tot['changed_proposals_current_correct_then_wrong']+=int((uc&~vc&ch).sum())
    return tot
if __name__=='__main__':
    out={}
    for file in ('confirm.json','scale.json'):
        r=json.loads(Path(file).read_text());out[file]=dict(
          current_pair=intersection(r,'current_independent','current_shared'),
          stale_pair=intersection(r,'stale_independent','stale_shared'),
          fresh_vs_stale_same_eval=intersection(r,'stale_independent','stale_channel_indistinguishable'),
          indistinguishable=indistinguishable(r))
    Path('paired_analysis.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out,indent=2))
