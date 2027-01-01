"""Independent actual source owner, archived score-only onset representation comparison."""
import hashlib,json,sys,time
from pathlib import Path
import torch
import panel as rp
from native_flat_scope import require,t_sha
from audit_onset_binding_alternatives import MODES,train,eval_rows
from audit_onset_transition_jacobian import basis
from compact_palette_credit import load_compact
from fast_compact_tdr import E
def run(actual,palette,manifest,assets,tmp):
 raw=actual.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text());require(x['status']=='complete'and x['root_restored']and x['seed']==m['seed'],'complete independent native owner')
 E0=basis(x['seed'],x['shape'],assets,tmp);e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);p=load_compact(palette,e,m['archive_sha']);require(p.full_W_sha==x['transition_shadow_initial']['original_W_sha'],'exact independent actual initial native W')
 initial=torch.zeros(516,50257);initial[128:384]=p.base;panel={q.source_id:q for q in rp.source_panel()};ids=x['panel'];out={}
 current={z['current_W']for z in x['transition_shadow_trained'].values()if z['status']=='complete'};require(len(current)==1,'exact actual observed trained W pin')
 for mode in MODES:
    t=time.perf_counter();W=initial.clone();info=train(W,x['lessons'],mode,E0,panel,False);r={}
    if mode=='raw_square':require(t_sha(W)==next(iter(current)),'exact independent actual original learned W')
    for arm in ('cue_token_bound','cue_token_position'):
      r[arm]=eval_rows(x['arms'][arm]['evaluations'],W,W,mode,E0,panel,ids,(),False)
    extra={}
    for arm,a in x.get('post_position_teaching',{}).get('arms',{}).items():
      if a.get('transition_shadow',{}).get('status')!='complete':continue
      Q=W.clone();a_info=train(Q,a['lessons'],mode,E0,panel,False)
      if mode=='raw_square':require(t_sha(Q)==a['transition_shadow']['current_W'],'exact independent actual post-teacher W')
      extra[arm]=dict(train=a_info,position=eval_rows(a['results']['position']['evaluations'],Q,Q,mode,E0,panel,tuple(a['results']['position']['evaluations']),(),False))
    out[mode]=dict(training=info,rows=r,post=extra,elapsed_s=time.perf_counter()-t)
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),basis_sha=t_sha(E0),modes=out,no_native_return=True,detached_recorded_budget_training=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
