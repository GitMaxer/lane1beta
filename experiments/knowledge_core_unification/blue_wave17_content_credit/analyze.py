"""Analyze actual native teacher vs free read; separate W and geometry effects."""
import argparse,json,collections
from pathlib import Path
import numpy as np

def stats(x):
 return dict(n=len(x),median=float(np.median(x)) if x else None,min=float(min(x)) if x else None,max=float(max(x)) if x else None)
def cosine(x,y):
 d=np.linalg.norm(x)*np.linalg.norm(y);return None if d<=1e-12 else float(x@y/d)
def analyze(native_path,trace_path):
 native=json.loads(native_path.read_text());trace=[json.loads(line)for line in trace_path.read_text().splitlines()];arms=list(native['arms']);cases={r['prompt']:r for r in native['cases']};tokens={};current=0;free=collections.defaultdict(list);teacher=collections.defaultdict(list)
 # Each arm: n pre cases, train waves, n post cases. Free observed calls
 # associated by actual prompt and ordering. One arm at a time.
 pending_arm=0;phase='pre';case_n=0;active=None
 for r in trace:
  if r['kind']=='train_begin':
   tokens[r['arm']]=r['probe_tokens'];pending_arm=r['arm'];phase='train'
  elif r['kind']=='teacher':teacher[r['arm']].append(r)
  elif r['kind']=='train_end':phase='post'
  elif r['kind']=='free_begin':
   if phase=='post' and case_n>=len(cases):pending_arm+=1;phase='pre';case_n=0
   active=(pending_arm,phase,r['prompt'])
  elif r['kind']=='free':free[active[:2]].append(r)
  elif r['kind']=='free_end':
   if phase=='post':case_n+=1
   active=None
  if r['kind']=='train_begin' and r['wave']==1:case_n=0
 answer_id={}
 # Native answer codebook index order from original ANSWER fixture known words
 from ..blue_wave17_hypergraph.native_candidate import ANSWER
 report={}
 for i,arm in enumerate(arms):
  ids=tokens[i];mapping=dict(zip(ANSWER,ids[:3]));eos=ids[-1];col={t:j for j,t in enumerate(ids)};rows=teacher[i];post=[r for r in free[i,'post']if r['pos']==0];pre=[r for r in free[i,'pre']if r['pos']==0]
  # actual target for the first generated step is a retrospective case label.
  assert len(post)==len(cases) and len(pre)==len(cases),(arm,len(pre),len(post))
  for rr in (*pre,*post):assert rr['score']['vocab']==50257
  W=np.asarray(post[0]['w']);assert all(np.array_equal(W,np.asarray(r['w']))for r in post),'evaluation write'
  onset=[r for r in rows if r['onset']and r['target']!=eos and r['eventful']];stop=[r for r in rows if not r['onset']and r['target']==eos and r['eventful']];last=[r for r in onset if r['wave']==max(q['wave']for q in rows)];stop_last=[r for r in stop if r['wave']==max(q['wave']for q in rows)]
  teacher_margin=[float((W[col[r['target']]]-W[col[eos]])@np.asarray(r['read']))for r in last]
  teacher_stop_margin=[float(W[col[eos]]@np.asarray(r['read'])-np.max(W[:3]@np.asarray(r['read'])))for r in stop_last]
  def margins(rs):return [r['score']['probe'][str(mapping[cases[r['prompt']]['answer']])]['score']-r['score']['probe'][str(eos)]['score']for r in rs if r['eventful']]
  def ranks(rs):return [r['score']['probe'][str(mapping[cases[r['prompt']]['answer']])]['rank']for r in rs if r['eventful']]
  per=[]
  for r in post:
   t=mapping[cases[r['prompt']]['answer']];q=np.asarray(r['read']);same=[cosine(q,np.asarray(a['read']))for a in last if a['target']==t];st=[cosine(q,np.asarray(a['read']))for a in stop_last];same=[x for x in same if x is not None];st=[x for x in st if x is not None];per.append(dict(prompt=r['prompt'],split=cases[r['prompt']]['split'],expected=t,eventful=r['eventful'],rank=r['score']['probe'][str(t)]['rank'],margin=r['score']['probe'][str(t)]['score']-r['score']['probe'][str(eos)]['score'],max_same_onset=max(same)if same else None,max_stop=max(st)if st else None))
  # Factorial read-projection components: for paired native first/STOP read and
  # same final W, observe cosine and margin. No W writes or post-hoc adjustment.
  teacher_before=[r['score']['probe'][str(r['target'])]['score']-r['score']['probe'][str(eos)]['score']for r in last]
  report[arm]=dict(teacher_rows=len(rows),onset_eventful=len(onset),stop_eventful=len(stop),last_wave_onset=len(last),teacher_onset_pre_update_margin=stats(teacher_before),teacher_onset_final_W_margin=stats(teacher_margin),teacher_STOP_final_W_margin=stats(teacher_stop_margin),pre_free_rank=stats(ranks(pre)),post_free_rank=stats(ranks(post)),pre_free_margin=stats(margins(pre)),post_free_margin=stats(margins(post)),teacher_final_positive=sum(m>0 for m in teacher_margin),post_free_positive=sum(m>0 for m in margins(post)),exact=native['arms'][arm]['post']['completed_correct'],score_closure_max=max(r['closure']for r in (*rows,*pre,*post)),cases=per)
 return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=analyze(a.native,a.trace);a.out.write_text(json.dumps(r,indent=2));print(json.dumps({k:{a:b for a,b in v.items()if a!='cases'}for k,v in r.items()},indent=2))
