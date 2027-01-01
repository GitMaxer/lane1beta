"""Prospective baseline admission and incremental-held gate; no native writes."""
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified

def classify(rows,cases,wanted,reports):
 stats=[];protect=[];eventful=True
 for c in cases:
  ident=c['id'];q=qualified([r for r in rows if r['id']==ident],tuple(wanted));r=next(v for v in reports if v['case_id']==ident);ok=q['completed'] and r['completed_correct'] and r['learned_eos'];eventful=eventful and bool(q['observations']);stats.append(dict(id=ident,complete=bool(ok),reason=q['status'],prefix=q['observed_prefix'],evidence=len(q['observations'])))
  if ok:protect.append(ident)
 if len(protect)==len(cases):mode='baseline_noop'
 elif not eventful:mode='missing_actual_prefix_refusal'
 else:mode='fit_replacement_candidate'
 return dict(mode=mode,protected_ids=tuple(protect),stats=stats)

def candidate_preserves(stats,protected):
 return all(next((r['complete'] for r in stats if r['id']==ident),False) for ident in protected)

def incremental(A,C,S):
 a={r['case_id']:bool(r['completed_correct'] and r['learned_eos']) for r in A};c={r['case_id']:bool(r['completed_correct'] and r['learned_eos']) for r in C};s={r['case_id']:bool(r['completed_correct'] and r['learned_eos']) for r in S}
 if not a.keys()==c.keys()==s.keys() or not a:raise ValueError('matched independent held IDs')
 regression=sum(a[k] and not c[k] for k in a);n=tuple(sum(v.values()) for v in (a,c,s));return dict(A=n[0],C=n[1],S=n[2],regression=regression,incremental_success=bool(n[1]>max(n[0],n[2]) and regression==0))
