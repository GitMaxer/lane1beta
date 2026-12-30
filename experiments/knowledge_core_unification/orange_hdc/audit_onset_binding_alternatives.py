"""Archived actual feature counterfactual onset coding + equal recorded local norm budget."""
import hashlib,json,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
import panel as rp
from native_flat_scope import require,t_sha
from native_identity_map import identity_mask
from audit_onset_transition_jacobian import basis,bind
from compact_palette_credit import load_compact
from fast_compact_tdr import E
from local_margin_credit import waterfill
MODES=('raw_square','absolute_linear','signed_linear','signed_square','signed_power_1_5')
def transform(f,sid,pos,mode,E0,panel,use_mask=True):
    if pos!=0:return f
    q=panel[sid];mask=identity_mask(516,q.cue.role,q.context.literal,q.operation,q.cue.literal,'identity_context')if use_mask else torch.ones_like(f);raw=f*mask;u=raw[:64];b=bind(u,E0)
    require(torch.equal(b.view(torch.int32),raw[128:384].view(torch.int32)),'actual original native ONSET transition byte proof')
    if mode=='raw_square':return f
    z=torch.cat((u,torch.zeros_like(u)))@E0
    z={'absolute_linear':lambda:z.abs(),'signed_linear':lambda:z,'signed_square':lambda:z*z.abs(),'signed_power_1_5':lambda:z*z.abs().sqrt()}[mode]()
    y=F.normalize(z,dim=0);require(abs(float(y.norm())-float(b.norm()))<1e-6,'equal actual ONSET transition block norm')
    out=f.clone();out[128:384]=y*mask[128:384];return out
def train(W,ls,mode,E0,panel,use_mask=True):
    n=0;norm=0.
    for l in ls:
      for i,c in enumerate(l['credit']):
        if not c['native_updated']:continue
        z=c['local'];f=torch.tensor(z['feature'],dtype=torch.float32);require(t_sha(f)==z['feature_sha'],'actual source teacher feature')
        f=transform(f,l['sid'],i,mode,E0,panel,use_mask);s=f@W;cert=z['certificate']
        if mode=='raw_square':require(t_sha(s)==z['pre_score_sha'],'original exact pre-score')
        nrm=float(f.double().norm());h,_=waterfill(s,z['target_col'],nrm,cert['stock_budget']);h*=cert.get('dose',1.);h*=cert['alpha'];ids=torch.where(h!=0)[0];old=W[:,ids].clone()
        if len(ids)and not cert['rounded_rejected']:W[:,ids]=(old.double()+f.double()[:,None]/nrm*h[ids][None,:]).to(W)
        applied=float((W[:,ids]-old).double().norm());require(applied<=cert['stock_budget']+2e-6,'same recorded bounded local norm')
        if mode=='raw_square':require(t_sha(f@W)==z['post_score_sha'],'original exact post-score')
        n+=1;norm+=applied
    return dict(scored=n,applied_norm_sum=norm)
def eval_rows(a,W,P,mode,E0,panel,old_ids,new_ids,use_mask=True):
    rows=[]
    for sid,z in a.items():
      w=W if sid in old_ids else P
      for r in z['rows']:
        if 'feature'not in r:continue
        f=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(f)==r['feature_sha'],'actual source free feature')
        f=transform(f,sid,r['position'],mode,E0,panel,use_mask);s=f@w
        if mode=='raw_square':require(t_sha(s)==r['scores_sha'],'original exact actual free score')
        target=r['target'];v=s.clone();v[target]=-torch.inf
        rows.append(dict(source=sid,position=r['position'],train=sid.startswith('train'),old=sid in old_ids,actual_prefix=r['prefix'],target=target,winner=int(s.argmax()),winner_correct=bool(s.argmax()==target),margin=float(s[target]-v.max()),eventful=r['eventful']))
    return rows
def run(actual,palette,manifest,assets,tmp):
 raw=actual.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text());require(x['status']=='complete'and x['root_restored']and x['seed']==m['seed'],'complete actual source owner')
 a=x['B_arms']['source_synaptic_bank'];E0=basis(x['seed'],x['shape'],assets,tmp);e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);p=load_compact(palette,e,m['archive_sha']);initial=torch.zeros(516,50257);initial[128:384]=p.base
 panel={q.source_id:q for q in rp.source_panel()};out={}
 for mode in MODES:
    t=time.perf_counter();W=initial.clone();aa=train(W,x['A_lessons'],mode,E0,panel);P=W.clone();b1=train(P,a['lessons'][:len(x['B'])],mode,E0,panel);b1rows=eval_rows(a['evaluations']['B1'],W,P,mode,E0,panel,x['A']+x['AH'],x['B']+x['BH'])
    if mode=='raw_square':require(t_sha(W)==a['base_W']and t_sha(P)==a['observed_score_crossover']['B1_W_pins']['new'],'exact original learned common and B1 W')
    b3=train(P,a['lessons'][len(x['B']):],mode,E0,panel);b3rows=eval_rows(a['evaluations']['B3'],W,P,mode,E0,panel,x['A']+x['AH'],x['B']+x['BH'])
    if mode=='raw_square':require(t_sha(P)==a['observed_score_crossover']['B3_W_pins']['new'],'exact original learned B3 W')
    out[mode]=dict(A=aa,B1=b1,B3_later=b3,B1rows=b1rows,B3rows=b3rows,elapsed_s=time.perf_counter()-t)
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),basis_sha=t_sha(E0),modes=out,no_native_return=True,detached_recorded_budget_training=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
