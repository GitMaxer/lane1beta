"""Archived mathematical counterfactual source-private rebuild, no live W restoration."""
import hashlib,json,sys
from pathlib import Path
import torch
import panel as rp
from benchmark_prepared_fact_view import actual
from private_bank_dependency import build,requalify,snapshot_pin
from compact_palette_credit import load_compact
from fast_compact_tdr import E
from native_flat_scope import require,t_sha
from audit_exact_credit_replay import replay
from local_margin_credit import waterfill
def one(W,c,exact=False):
 z=c['local'];f=torch.tensor(z['feature'],dtype=torch.float32);require(t_sha(f)==z['feature_sha'],'actual source archived feature')
 s=f@W;cert=z['certificate']
 if exact:require(t_sha(s)==z['pre_score_sha'],'original exact local pre-score')
 n=float(f.double().norm());h,_=waterfill(s,z['target_col'],n,cert['stock_budget']);h*=cert.get('dose',1.);h*=cert['alpha'];ids=torch.where(h!=0)[0];old=W[:,ids].clone()
 if len(ids)and not cert['rounded_rejected']:W[:,ids]=(old.double()+f.double()[:,None]/n*h[ids][None,:]).to(W)
 if exact:require(t_sha(f@W)==z['post_score_sha'],'original exact local post-score')
 return ids,W[:,ids].double()-old.double()
def run(path,ledger_manifest,palette,pm,assets):
 raw=path.read_bytes();x=json.loads(raw);l=json.loads(ledger_manifest.read_text());m=json.loads(pm.read_text());require(x['status']=='complete'and x['root_restored'],'complete historical actual source bank')
 snaps=build(raw,l);snap=snaps[-1];qreg,facts,qs=actual();queries={a.source_id:(a,b,op)for a,b,op in qs};dep=snap.dependencies[0];q=next(q for q in rp.source_panel()if q.source_id==dep.source)
 try:
    original=requalify(snap,qreg,facts,queries,snapshot_pin(snap));require(original['all_current'],'actual original all historical sources current')
    f=next(f for f in rp.observed_facts()if f.context.literal==q.context.literal and getattr(f,q.cue.role).literal==q.cue.literal)
    occ=next(v for v in facts.sources._occ.values()if v.source_id==f.source_id and v.role=='giver');facts.sources.revoke(occ.occurrence_id)
    current=requalify(snap,qreg,facts,queries,snapshot_pin(snap));require(not current['all_current'],'actual strict historical bank refused')
 finally:facts.close()
 allowed={z['source']for z in current['rows']if z['status']=='current_exact'};revoked={d.source for d in snap.dependencies}-allowed;require(allowed and revoked,'mixed current/obsolete actual source dependencies')
 e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);p=load_compact(palette,e,m['archive_sha']);A=torch.zeros(516,50257);A[128:384]=p.base;replay(A,x['A_lessons']);a=x['B_arms']['source_synaptic_bank'];require(t_sha(A)==a['base_W'],'exact actual common A W')
 historical=A.clone();removed={}
 for lesson in a['lessons']:
    for c in lesson['credit']:
      if not c['native_updated']:continue
      ids,delta=one(historical,c,True)
      if lesson['sid']in revoked:
        for i,col in enumerate(ids.tolist()):
          if col not in removed:removed[col]=torch.zeros(516,dtype=torch.float64)
          removed[col]+=delta[:,i]
    require(t_sha(historical)==lesson['bank_write']['after_W'],'actual original private W step exact')
 require(t_sha(historical)==snap.W_sha,'actual historical private final W exact')
 subtraction=historical.clone()
 for col,d in removed.items():subtraction[:,col]=(historical[:,col].double()-d).to(subtraction)
 rebuilt=A.clone();used=[]
 for lesson in a['lessons']:
   if lesson['sid']not in allowed:continue
   for c in lesson['credit']:
    if c['native_updated']:one(rebuilt,c,False)
   used.append(lesson['sid'])
 rows=[]
 for sid,z in a['evaluations']['B3'].items():
   if sid not in x['B']+x['BH']:continue
   r=z['rows'][0];f=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(f)==r['feature_sha']and t_sha(f@historical)==r['scores_sha'],'actual historical original B first source score')
   identity=next(q for q in rp.source_panel()if q.source_id==sid);valid=any(t.context.literal==identity.context.literal for t in rp.source_panel()if t.source_id in allowed)
   target=r['target'];q=dict(source=sid,diagnostic_historical_revoked_context=not valid,train=sid in x['B'],modes={})
   for k,W in [('historical',historical),('subtraction',subtraction),('recomputed',rebuilt),('base',A)]:
      score=f@W;v=score.clone();v[target]=-torch.inf;q['modes'][k]=dict(winner=int(score.argmax()),target=target,correct_first=bool(score.argmax()==target),margin=float(score[target]-v.max()))
   rows.append(q)
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),original_current=original,current=current,allowed=sorted(allowed),revoked=sorted(revoked),recomputed_lessons=used,historical_sha=t_sha(historical),subtraction_sha=t_sha(subtraction),recomputed_sha=t_sha(rebuilt),subtraction_equals_recompute=bool(torch.equal(subtraction.view(torch.int32),rebuilt.view(torch.int32))),different_columns=int((subtraction.view(torch.int32)!=rebuilt.view(torch.int32)).any(0).sum()),base_W_exact=t_sha(A)==a['base_W'],rows=rows,no_native_return=True,not_unlearning_proof=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
