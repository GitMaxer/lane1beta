"""Small synthetic exact oracles/transport controls, no native host ticks."""
import copy,itertools,math,random,unittest
from types import SimpleNamespace
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y567.edge_g import *
from experiments.knowledge_core_unification.yellow.y567.feedback import capture_feedback,verify_current as verify_feedback_current,FeedbackScope,observe_pre,FeedbackScore,FeedbackBudget,select_feedback,verify_feedback,get_feedback_shares
from experiments.knowledge_core_unification.yellow.y567.transport import verify_feedback_transport,verify_mesh_transport
from experiments.knowledge_core_unification.yellow.y567.temperature import make_row,fit,verify_temperature
from experiments.knowledge_core_unification.yellow.y567.instrument_feedback import capture_one

def H():
 h=np.zeros((64,4),dtype='f8');h[0,0]=-0.;h[0,1]=1.;return h
def uid(s):return digest([s])
def mesh_arrays(z=4,p=4,k=2):
 a=np.array([[[s,(s+1)%p] for s in range(p)] for _ in range(z)],dtype='i8');a[0,0,1]=0 # duplicate destination in distinct slot
 b=np.array([[s,(s+1)%p] for s in range(p)],dtype='i8');w=np.full(a.shape,.5,dtype='f4');w[0,1,1]=0.;v=np.full(b.shape,.5,dtype='f4')
 return a,b,w,v
def topo(owner='a'*64,z=4):
 a,b,w,v=mesh_arrays(z);return architecture(owner,3,a,w>0,b,v>0,digest([fingerprint(w),fingerprint(v)]))
def Mscope(g,h,root='b'*64):return Scope(g.owner_pin,g.generation,g.identity,root,11,'c'*64,h_fingerprint(h),'d'*64,'neutral')
def conn(src,dst,p=128):
 idx=torch.tensor([[i,(i+1)%4,i] for i in range(4)],dtype=torch.long)
 w=torch.ones((4,3,32,32),dtype=torch.float32);w[0,0,0,0]=-1.
 return SimpleNamespace(n_pre=p,n_post=p,n_blocks_pre=4,n_blocks_post=4,block_size=32,active_blocks_per_row=3,crossover_density=.45,col_indices=idx,block_weights=w)
def cortex():
 return SimpleNamespace(n_columns=4,neurons_per_column=128,inter_column_32x32={(s,(s+d)%4):conn(s,(s+d)%4) for s in range(4) for d in (1,2)})
def Fscope(g,h,owner='a'*64,source='c'*64):return FeedbackScope(g.owner_pin,g.generation,g.identity,'b'*64,11,source,h_fingerprint(h),'d'*64,'neutral')
def fobs(g,scope,h,safe=True):
 a=[np.zeros((1,128),dtype='f4') for _ in range(4)];a[0][0,0]=1;a[1][0,2]=1;a[2][0,1]=1
 last=[10,10,10,9];ch=dict(tick=10,phase='awake',atp=[.8,.8,.8,.8 if safe else .1],ado=[.1]*4,global_ado=.1)
 return a,observe_pre(scope,g,h,a,last,(2,3),ch,'e'*64)
def feedback_trace(graph,scope,h,obs,events,amps=None):
 r=[];targets=[]
 for dst in obs['active_targets']:
  outputs=[]
  for src in dict.fromkeys(((dst-1)%4,(dst-2)%4)):
   e=next((x for x in graph.edges if x.identity==(src,dst)),None)
   if e is None:continue
   v=np.zeros((1,128),dtype='f4')
   if np.any(events[src]):v[0,0]=float(amps.get((src,dst),1.) if amps else (1 if src%2==0 else -1))
   r.append(dict(edge=e.identity,tick=scope.tick,root_sha=scope.root_sha,index_sha=e.index_sha,weight_sha=e.weight_sha,source_event=events[src],output=v));outputs.append(v)
  v=np.zeros((1,128),dtype='f4')
  for x in outputs:v=v+x
  ws=np.zeros((1,128),dtype='f4');ws[0,1]=.25
  targets.append(dict(target=dst,connector_sum=v,workspace=ws,actual_x_fb=v+ws))
 return r,targets
class Tests(unittest.TestCase):
 def test_architecture_no_fabricate_and_shares(self):
  h=H();g=topo();scope=Mscope(g,h);ids={e.identity:e for e in g.edges};self.assertIn(('zonal',0,0,0,0),ids);self.assertIn(('zonal',0,0,1,0),ids);self.assertNotIn(('zonal',0,1,1,2),ids)
  scores=[Score(e.identity,scope.identity,i+1,float(i),10,'e'*64) for i,e in enumerate([ids[('zonal',0,0,0,0)],ids[('zonal',0,0,1,0)],ids[('zonal',1,0,0,0)],ids[('recurrent',-1,0,0,0)]])]
  required=(('zonal',0,0),('zonal',1,0));c=Costs((1,1,1,1),5,2);r=select(h,g,scope,scores,(True,)*4,required,c);self.assertEqual(r['status'],'configured_candidate_only');self.assertTrue(verify(r,h,g,scope,scores,(True,)*4,required,c));self.assertFalse(r['physical_authority']);v=ephemeral_shares(r,g);self.assertEqual(v['zone_units'][0,0].sum(),Q);self.assertTrue(np.signbit(h[0,0]))
 def test_unknown_unsafe_and_no_zone_to_zone(self):
  h=H();g=topo();s=Mscope(g,h);e=next(x for x in g.edges if x.kind=='zonal' and x.zone==0);score=Score(e.identity,s.identity,1,1.,10,'e'*64);r=select(h,g,s,[score],(False,True,True,True),(e.sender,),Costs((1,1,1,1),9,2));self.assertEqual(r['status'],'refused_required_coverage')
  with self.assertRaises(ValueError):select(h,g,s,[Score(('zonal',0,0,0,3),s.identity,1,1.,10,'e'*64)],(True,)*4,(),Costs((1,1,1,1),9,2))
  with self.assertRaises(ValueError):select(h,g,s,[Score(e.identity,s.identity,1,1.,11,'e'*64)],(True,)*4,(),Costs((1,1,1,1),9,2))
 def test_exact_mesh_selector_oracle(self):
  rng=random.Random(567);h=H();g=topo();s=Mscope(g,h)
  for i in range(30):
   edges=rng.sample(list(g.edges),8);scores=[Score(e.identity,s.identity,rng.randrange(-3,6),rng.uniform(-1,1),10,'e'*64) for e in edges];c=Costs((1,2,1,2),rng.randrange(0,10),2);safe=tuple(bool(rng.randrange(2)) for _ in range(4));required=tuple(sorted({e.sender for e in edges[:3]}));r=select(h,g,s,scores,safe,required,c);best=None
   for mask in range(1<<len(edges)):
    ee=[e for j,e in enumerate(edges) if mask>>j&1];zz={e.zone for e in ee if e.kind=='zonal'};cost=sum(c.zone[z] for z in zz)+sum(e.cost for e in ee)
    if len(zz)>c.active_cap or not all(safe[z] for z in zz) or cost>c.budget:continue
    key=(-len(set(required)&{e.sender for e in ee}),-sum(scores[j].utility for j in range(len(edges)) if mask>>j&1),cost,tuple(sorted(e.identity for e in ee)))
    if best is None or key<best:best=key
   self.assertEqual(tuple(r['selected']),best[3]);self.assertEqual(r['cost'],best[2])
 def test_exact_positive_rounding(self):
  ids=(('a',),('b',),('c',));w=normalized([0,0,0],1.,ids,units=7);self.assertEqual(w,(3,2,2));q=normalized([-32,32],.25,ids[:2]);self.assertEqual(sum(q),Q);self.assertGreaterEqual(min(q),1)
 def test_feedback_actual_architecture_and_candidate(self):
  c=cortex();g=capture_feedback(c,'a'*64,3);self.assertEqual(len(g.edges),8);self.assertTrue(verify_feedback_current(g,c));h=H();scope=Fscope(g,h);a,obs=fobs(g,scope,h)
  # source1/0 to destination2; both actual previous events nonzero.
  candidates=[FeedbackScore(e.identity,obs['sha'],2,0.,'f'*64) for e in g.edges];r=select_feedback(h,g,scope,obs,candidates,(2,),FeedbackBudget((1,1,1,1),40,2));self.assertEqual(r['status'],'configured_feedback_candidate_only');self.assertTrue(verify_feedback(r,h,g,scope,obs,candidates,(2,),FeedbackBudget((1,1,1,1),40,2)));d=get_feedback_shares(r,g);self.assertFalse(d['physical_authority']);self.assertEqual(sum(v for k,v in d['units'].items() if k[1]==2),Q)
  # Changing raw signed connector weight invalidates architecture pin.
  c.inter_column_32x32[(0,1)].block_weights[0,0,0,0]=-.5
  with self.assertRaises(ValueError):verify_feedback_current(g,c)
 def test_feedback_exact_oracle(self):
  rng=random.Random(5672);g=capture_feedback(cortex(),'a'*64,3);h=H();s=Fscope(g,h)
  for _ in range(40):
   events,obs=fobs(g,s,h,safe=bool(rng.randrange(2)))
   scores=[FeedbackScore(e.identity,obs['sha'],rng.randrange(-5,9),rng.uniform(-1,1),'f'*64) for e in g.edges]
   budget=FeedbackBudget((1,2,3,4),rng.randrange(0,70),2);required=tuple(sorted(rng.sample([2,3],rng.randrange(3))));r=select_feedback(h,g,s,obs,scores,required,budget)
   best=None
   for mask in range(1<<len(g.edges)):
    es=[e for i,e in enumerate(g.edges) if mask>>i&1]
    if any(not e.nonzero or not obs['nonzero'][e.source] or not obs['safe'][e.source] or not obs['safe'][e.target] or e.target not in obs['active_targets'] for e in es):continue
    targets={e.target for e in es};cost=sum(e.tile_cost for e in es)+sum(budget.zone_cost[z] for z in targets)
    if len(targets)>budget.active_cap or cost>budget.budget:continue
    key=(-len(set(required)&targets),-sum(scores[i].utility for i in range(len(scores)) if mask>>i&1),cost,tuple(e.identity for e in es))
    if best is None or key<best:best=key
   self.assertEqual(tuple(r['selected']),best[3]);self.assertEqual(r['cost'],best[2])
 def test_readonly_hook_exact_actual_call_contract(self):
  c=cortex();g=capture_feedback(c,'a'*64,3);h=H();s=Fscope(g,h);ev,obs=fobs(g,s,h)
  c.global_clock_tick=10;c.column_last_active_tick=[10,10,10,9];c.columns=[SimpleNamespace(step=lambda x_fb:x_fb) for _ in range(4)]
  c._previous_tick_col_spikes=lambda :[torch.from_numpy(e.copy()) for e in ev]
  c.route_top_k_columns=lambda x_in,previous_col_spikes:((2,3),torch.tensor([0.,0.,1.,1.]))
  for eid,e in c.inter_column_32x32.items():
   def forward(x_pre,_eid=eid):
    out=torch.zeros_like(x_pre)
    if torch.any(x_pre):out[0,0]=1 if _eid[0]%2==0 else -1
    return out
   e.forward=forward
  def step(x_in,learn=False,broadcast=None):
   c.global_clock_tick+=1;prior=c._previous_tick_col_spikes();route,_=c.route_top_k_columns(x_in,previous_col_spikes=prior)
   out=[]
   for dst in route:
    fb=torch.zeros((1,128),dtype=torch.float32)
    for src in dict.fromkeys(((dst-1)%4,(dst-2)%4)):fb=fb+c.inter_column_32x32[(src,dst)].forward(prior[src])
    if broadcast is not None:fb=fb+broadcast
    out.append(c.columns[dst].step(x_fb=fb))
   return out
  c.step=step;bc=torch.zeros((1,128),dtype=torch.float32);bc[0,1]=.25
  x,r=capture_one(c,g,s,h,obs['chemistry'],lambda:c.step(torch.zeros((1,128)),learn=False,broadcast=bc),evidence_kind='synthetic')
  self.assertEqual(len(r['transport']['rows']),4);self.assertEqual(float(x[0][0,0]),0.);self.assertEqual(float(x[0][0,1]),.25)
  self.assertTrue(verify_feedback_current(g,c));self.assertTrue(c.step is step);self.assertFalse(r['physical_authority'])
 def test_feedback_stale_and_unsafe(self):
  g=capture_feedback(cortex(),'a'*64,1);h=H();s=Fscope(g,h);a,obs=fobs(g,s,h,safe=False);scores=[FeedbackScore(e.identity,obs['sha'],1,0.,'f'*64) for e in g.edges];r=select_feedback(h,g,s,obs,scores,(3,),FeedbackBudget((1,)*4,100,2));self.assertEqual(r['status'],'refused_required_target_coverage')
  a[3][0,0]=1
  with self.assertRaises(ValueError):observe_pre(s,g,h,a,[10,10,10,9],(2,3),obs['chemistry'],'e'*64)
 def test_feedback_signed_transport_and_corruption(self):
  g=capture_feedback(cortex(),'a'*64,3);h=H();s=Fscope(g,h);events,obs=fobs(g,s,h);reads,targets=feedback_trace(g,s,h,obs,events);r=verify_feedback_transport(g,s,h,obs,reads,targets,evidence_kind='synthetic');self.assertFalse(r['causal_effect']);self.assertEqual(len(r['rows']),4);self.assertTrue(any(x['nonzero_transport'] for x in r['rows']))
  # Opposite signed outputs into target2 cancel, still observed edges.
  self.assertEqual(float(targets[0]['connector_sum'][0,0]),0.)
  bad=copy.deepcopy(targets);bad[0]['actual_x_fb'][0,0]=1.
  with self.assertRaises(ValueError):verify_feedback_transport(g,s,h,obs,reads,bad,evidence_kind='synthetic')
  with self.assertRaises(ValueError):verify_feedback_transport(g,s,h,obs,reads[:-1],targets,evidence_kind='synthetic')
 def test_mesh_transport(self):
  z,p,k=2,4,2;a,b,w,v=mesh_arrays(z,p,k);graph=architecture('a'*64,3,a,w>0,b,v>0,digest([fingerprint(w),fingerprint(v)]));h=H();scope=Mscope(graph,h);sp=torch.zeros(z,1,p);sp[0,0,0]=1;prior=torch.tensor([[0.,1.,0.,0.]])
  zp=sp.unsqueeze(-1)*torch.from_numpy(w).unsqueeze(1);rp=prior.unsqueeze(-1)*torch.from_numpy(v).unsqueeze(0);projected=torch.zeros(z,1,p);projected.scatter_add_(2,torch.from_numpy(a).unsqueeze(1).reshape(z,1,-1),zp.reshape(z,1,-1));rf=torch.zeros(1,p);rf.scatter_add_(1,torch.from_numpy(b).reshape(1,-1),rp.reshape(1,-1))
  zw=torch.ones(z);lg=torch.full((z,),.8);ne=torch.ones(z);release=1.;ret=.7;qual=projected*zw.view(z,1,1)*lg.view(z,1,1)*ne.view(z,1,1)*release;ri=.85*prior;rg=.15*rf;rec=ret*(ri+rg);winner,wz=qual.max(0);wz=torch.where(winner>0,wz,torch.full_like(wz,-1));act=torch.maximum(winner,rec).clamp(0,2);src=torch.where(act>0,torch.where(rec>winner,torch.full_like(wz,-2),wz),torch.full_like(wz,-1))
  raw=dict(zone_targets=a,recurrent_targets=b,zone_weights_map=w,recurrent_weights_map=v,spikes=sp.numpy(),prior_state=prior.numpy(),zonal_raw_products=zp.numpy(),recurrent_raw_products=rp.numpy(),projected=projected.numpy(),recurrent_field=rf.numpy(),qualified=qual.numpy(),zone_participation=zw.numpy(),local_gain=lg.numpy(),ne_gain=ne.numpy(),global_release_gain=release,retention=ret,recurrent_identity=ri.numpy(),recurrent_graph=rg.numpy(),recurrent_candidate=rec.numpy(),winner_zone=wz.numpy(),final_source=src.numpy(),activity=act.numpy())
  r=verify_mesh_transport(graph,scope,h,raw,evidence_kind='synthetic');self.assertFalse(r['physical_authority']);self.assertTrue(any(e['selected_lane'] for e in r['rows']));bad=copy.deepcopy(raw);bad['recurrent_field'][0,0]+=.001
  with self.assertRaises(ValueError):verify_mesh_transport(graph,scope,h,bad,evidence_kind='synthetic')
 def test_temperature_observed_share_owner_disjoint(self):
  h=H();rows=[];groups=[]
  for i in range(8):
   g=capture_feedback(cortex(),uid(('owner',i)),1);s=Fscope(g,h,source=uid(('source',i)));events,obs=fobs(g,s,h);reads,targets=feedback_trace(g,s,h,obs,events,amps={(0,2):2.,(1,2):1.,(1,3):1.,(2,3):1.});group=verify_feedback_transport(g,s,h,obs,reads,targets,evidence_kind='synthetic')
   groups.append(group);rows.append(make_row(group,[(0,2),(1,2)],[2*math.log(4),0.],score_tick=10,score_sha=uid(('score',i))))
  t=fit(rows,'neutral','feedback_signed_output_energy',groups=groups,synthetic=True);self.assertEqual(t['temperature'],2.);self.assertTrue(verify_temperature(t,rows,'neutral','feedback_signed_output_energy',groups=groups,synthetic=True));self.assertFalse(t['physical_authority'])
  with self.assertRaises(ValueError):fit(rows,'neutral','feedback_signed_output_energy',groups=groups)
  with self.assertRaises(ValueError):fit(rows,'neutral','feedback_signed_output_energy',groups=groups,synthetic=True,held_owners=[rows[0]['owner_pin']])
  with self.assertRaises(ValueError):fit(rows,'neutral','feedback_signed_output_energy',synthetic=True)
  tampered=copy.deepcopy(rows);tampered[0]['measures'][0]=(5,1);tampered[0]['sha']=digest({k:v for k,v in tampered[0].items() if k!='sha'})
  with self.assertRaises(ValueError):fit(tampered,'neutral','feedback_signed_output_energy',groups=groups,synthetic=True)
  self.assertEqual(fit(rows[:2],'neutral','feedback_signed_output_energy',synthetic=True)['status'],'calibration_refusal')

if __name__=='__main__':unittest.main()
