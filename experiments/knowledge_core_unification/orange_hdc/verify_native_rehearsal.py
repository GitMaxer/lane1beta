"""Independent frozen sparse rehearsal receipt verifier (not native replay)."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from native_rehearsal_capture import decode_array
from native_flat_scope import require,t_sha
from sparse_rehearsal import Candidate,choose
from ziwago.organism.trainer_handoff import data_sha256

def verify(x):
 S=decode_array(x['frozen_scores'],'<f8');require(data_sha256(torch.from_numpy(S))==x['score_sha'],'archived frozen score matrix SHA');X=[];ys=[];sources=[]
 for r in x['probe_records']:
  a=decode_array(r['feature'],'<f4');require(t_sha(torch.from_numpy(a))==r['feature_sha'],'actual source feature receipt SHA');X.append(a.astype(np.float64));ys.append(r['target_col']);sources.append(r['sid'])
 X=np.stack(X);y=np.asarray(ys,dtype=np.int64);require(S.shape==(len(X),50257),'full actual score geometry');cs=[]
 for r in x['source_deltas']:
  sid=r['sid'];cols=np.asarray(r['columns'],dtype=np.int64);d=np.zeros((X.shape[1],len(cols)),dtype=np.float64)
  for p in r['positions']:
   a=decode_array(p['delta'],'<f8');require(data_sha256(torch.from_numpy(a))==p['delta_sha'],'actual rounded native delta archive SHA');c=np.asarray(p['columns'],dtype=np.int64);j=np.searchsorted(cols,c);require(a.shape==(X.shape[1],len(c))and np.array_equal(cols[j],c),'exact sparse column binding');d[:,j]+=a;require(any(q['sid']==sid and q['target_col']==p['target_col']and q['feature_sha']==p['feature_sha']for q in x['probe_records']),'actual source position binding')
  require(data_sha256(torch.from_numpy(d))==r['delta_sha'],'exact aggregated delta archive');cs.append(Candidate(sid,x['contexts'][sid],x['source_pins'][sid],cols,X@d))
 require([c.source for c in cs]==x['eligible_sources'],'complete eligible actual sources');dense=choose(S,y,cs,x['source_pins'],mode='dense');sparse=choose(S,y,cs,x['source_pins']);short=choose(S,y,cs,x['source_pins'],mode='shortlist',shortlist=np.unique(y));require(dense==sparse==x['full']and short==x['shortlist'],'all candidate margins/objective and selection exact');return dict(score_sha=x['score_sha'],W_sha=x['W_sha'],actual_probes=len(X),candidate_count=len(cs),full_margin_objective_sha=dense['all_candidate_margin_objective_sha'],full_choice=dense['chosen'],shortlist_choice=short['chosen'],verified=True,actual_W_recomputed=False,native_replay=False,execution_permitted=False)
if __name__=='__main__':
 p=Path(sys.argv[1]);r=json.loads(p.read_bytes());require(r['status']=='complete'and r['root_restored']and r.get('qualification')=='OBSERVED_FORK','complete actual rehearsal fork required');o=verify(r['selection']);o.update(seed=r['seed'],source=p.name);Path(sys.argv[2]).write_text(json.dumps(o,indent=2)+'\n')
