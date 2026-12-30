"""Independent per-anchor mean control, actual static decoder-query component; no owner or weights."""
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from native_role_bridge import Calibration,Observation,Authority,Occurrence,Source,ExpressionGrant,plan,unit,query_sha,RUNTIME,ANGLE,VERIFY_COS
from native_role_bridge_component import source
SEEDS=(2903,2909,2917);A=5;CTX=9

def aligned(base,v):
 q=unit(base,64);v=unit(v,64);d=unit(v-q*(q@v),64);return np.asarray(np.linalg.norm(base.astype(float))*(math.cos(ANGLE)*q+math.sin(ANGLE)*d),np.float32)
def run(seed,kind,torch,Flat):
 rng=np.random.default_rng(seed);Q=np.linalg.qr(rng.normal(size=(64,24)))[0];X=rng.normal(size=(A,16));X/=np.linalg.norm(X,axis=1,keepdims=True);anchor=Q[:,:A].T;context=Q[:,A:A+CTX].T;levels=[.04]*9 if kind=='stable' else [.25]*6+[.8]*3
 obs=[];raw=[];owner=hashlib.sha256(f'static-component-no-owner:{seed}:{kind}'.encode()).hexdigest()
 for a in range(A):
  for c in range(CTX):
   x=anchor[a].astype(np.float32);p=(anchor[a]+levels[c]*context[c]).astype(np.float32);r=(anchor[a]+.6*levels[c]*context[c]+.03*Q[:,17+(a%5)]).astype(np.float32)
   q=Flat._decoder_query(torch.from_numpy(x),[torch.from_numpy(p),torch.from_numpy(r)]).numpy().copy();o=Observation(f'{a}:{c}',f'a{a}',f'source:{a}:{c}',1,f'context:{c}',tuple(map(float,X[a])),tuple(map(float,q)),query_sha(q),owner,RUNTIME,'native_component');obs.append(o);raw.append(dict(anchor=a,context=c,chart=X[a].tolist(),raw=x.tolist(),poles=[p.tolist(),r.tolist()],query=q.tolist(),sha=query_sha(q)))
 train=[o for o in obs if int(o.context_id.split(':')[1])<3];cal=[o for o in obs if 3<=int(o.context_id.split(':')[1])<6];test=[o for o in obs if int(o.context_id.split(':')[1])>=6];assert not {o.context_id for o in train}&{o.context_id for o in cal+test};assert not {o.context_id for o in cal}&{o.context_id for o in test}
 model=Calibration.fit(train,cal,scope='native_component');means={f'a{a}':unit(np.mean([unit(o.prepared,64)for o in train if o.anchor_id==f'a{a}'],axis=0),64)for a in range(A)};mean_ok={a:min(float(v@unit(o.prepared,64))for o in cal if o.anchor_id==a)>=VERIFY_COS for a,v in means.items()};ridge={a:model.project(a,tuple(map(float,X[int(a[1:])])),owner,RUNTIME,'native_component')for a in means if min(model.eligible[a])>=VERIFY_COS}
 # Source-bound actual plan, distinct opposing roles in the same source span.
 names=[f'entity-{a}'for a in range(A)];s=' '.join(names);data=s.encode();ctx='scene';sources=[Source('fact',1,data),Source('chart',1,b'chart'),Source('ground',1,b'ground'),Source('q1',1,b'role-one'),Source('q2',1,b'role-two')];occ=[Occurrence(f'o{a}','fact',1,ctx,f'a{a}',tuple(map(float,X[a])),(n,data.index(n.encode()),data.index(n.encode())+len(n)))for a,n in enumerate(names)];au=Authority(sources,occ,ctx,1)
 def receipt(a,role,query,sid):
  r=dict(schema='role-query-v1',authority_revision=1,query_raw=query,status='addressed',destination_role=role,candidates=[occ[a].evidence()],evidence=dict(query_chart_sources=['chart'],edit_rule_sources=[],grounding_sources=['ground'],occurrence_sources=[['fact',1]],event_chart_sources=['fact']));return r,ExpressionGrant(query,role,ctx,sid,1,(query,0,len(query)))
 base=Q[:,23].astype(np.float32);results=[]
 for o in test:
  a=int(o.anchor_id[1:]);opp=(a+1)%A;rr,g=receipt(a,'r1','role-one','q1');ss,h=receipt(opp,'r2','role-two','q2');target=unit(o.prepared,64);arms={}
  for k in ('stock','aligned','sham','opposite'):
   p=plan(base,0,0,rr,rr,au,g,model,owner_sha=owner,runtime_sha=RUNTIME,scope='native_component',arm=k,opposite=(ss,ss,h));arms[k]=dict(cos=float(unit(p.query,64)@target),changed=p.changed,status=p.status,angle=float(np.arccos(np.clip(unit(p.query,64)@unit(base,64),-1,1))))
  if mean_ok[o.anchor_id]:
   q=aligned(base,means[o.anchor_id]);arms['mean']=dict(cos=float(unit(q,64)@target),changed=True,angle=float(np.arccos(np.clip(unit(q,64)@unit(base,64),-1,1))))
  results.append(dict(a=a,c=o.context_id,ridge_cos=float(ridge[o.anchor_id]@target)if o.anchor_id in ridge else None,mean_cos=float(means[o.anchor_id]@target),mean_ok=mean_ok[o.anchor_id],ridge_mean_cos=float(ridge[o.anchor_id]@means[o.anchor_id])if o.anchor_id in ridge else None,arms=arms))
 # Existing gate permits cross-anchor context overlap: same source events remain distinct.
 cross_train=[];cross_cal=[]
 for a in range(A):
  rows=[o for o in obs if o.anchor_id==f'a{a}'];cross_train.extend([rows[a%3],rows[(a+1)%3]]);cross_cal.append(rows[(a+2)%3])
 accepted_cross=False
 try:Calibration.fit(cross_train,cross_cal,scope='native_component');accepted_cross=True
 except ValueError:pass
 assert {o.context_id for o in cross_train}&{o.context_id for o in cross_cal}
 return dict(seed=seed,kind=kind,rank=model.rank,rows=results,global_overlap_accepted=accepted_cross,raw=raw)
def main():
 p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('out',type=Path);a=p.parse_args();t=time.monotonic();torch,_,_,_,Flat,_=source(a.repo.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[run(s,k,torch,Flat)for s in SEEDS for k in ('stable','shift')];a.out.write_text(json.dumps(dict(rows=rows,seconds=time.monotonic()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
