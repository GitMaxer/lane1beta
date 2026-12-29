import json,sys,itertools
import numpy as np
from pathlib import Path
n=list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()));fr=[z for z in n if z['stage']=='train_free_read'];g=next(z for z in n if z['stage']=='fit_gate')['margin_gate'];caps=np.asarray(g['caps']);assert len(fr)==4 and all(z['eventful']and z['full_dot_error']<1e-5 for z in fr)
C=np.asarray([z['read']for z in fr]);code=fr[0]['actor_ids'];sgn=np.asarray([1 if z['target']==code[0]else -1 for z in fr]);A=C*sgn[:,None];old=np.asarray([z['known_scores'][code.index(z['target'])]-z['known_scores'][1-code.index(z['target'])]for z in fr]);out={}
for floor in (0.,.10,.20):
 b=floor-old;solutions=[]
 for k in range(1,len(b)+1):
  for ids in itertools.combinations(range(len(b)),k):
   B=A[list(ids)];q=np.linalg.pinv(B@B.T)@b[list(ids)];x=B.T@q;slack=A@x-b
   if q.min()>=-1e-8 and slack.min()>=-1e-8 and abs(slack[list(ids)]).max()<1e-8:
    # primal and dual of min .5||difference||^2; gap exact KKT certificate
    primal=.5*np.dot(x,x);dual=q@b[list(ids)]-.5*np.dot(x,x)
    solutions.append((np.linalg.norm(x),ids,slack,float(primal),float(dual)))
 assert solutions
 norm,ids,slack,primal,dual=min(solutions,key=lambda z:z[0]);out[str(floor)]={'minimum_actor_difference_norm':float(norm),'max_possible_under_individual_caps':float(caps[0]+caps[1]),'infeasible_certificate':bool(norm>caps[0]+caps[1]+1e-6),'min_slack':float(slack.min()),'active_train':[fr[i]['case']for i in ids],'primal_dual_gap':float(abs(primal-dual))}
p=[]
for i,j in itertools.combinations(range(len(fr)),2):
 if fr[i]['target']==fr[j]['target']:continue
 p.append({'cases':[fr[i]['case'],fr[j]['case']],'L2':float(np.linalg.norm(C[i]-C[j])),'cosine':float(C[i]@C[j]/(np.linalg.norm(C[i])*np.linalg.norm(C[j]))),'old_target_margins':[float(old[i]),float(old[j])]})
print(json.dumps({'floors':out,'opposite_actor_train_pairs':p,'scope':'train-only detached lower bound, even without any STOP or other vocabulary constraints'},indent=2))
