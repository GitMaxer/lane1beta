"""Nested physical grounded field factorization on actual source packets; detached hybrid only."""
import argparse,hashlib,json,math
from pathlib import Path
import torch
import torch.nn.functional as F
from trajectory_alignment import Observer,run as alignment_run,rebuild,distance
from independent_run import edit
from probe import sha

FACTORS=('winner_mass','zone_afferent','population','prior','encoder')
def field_from(mass,afferents):
 return F.adaptive_avg_pool1d((mass[:,:,None]*afferents).movedim(0,-1),4).movedim(-1,0).contiguous()
def packet(o,frames):
 aff=torch.stack([f.zone_afferents[:,0,:] for f in frames]).detach().clone();out=[]
 for f in frames:
  a=f.mesh_activity[0];src=f.mesh_final_source[0];m=a.new_zeros(aff.shape[1]);m.scatter_add_(0,src.long().clamp_min(0),a*(src>=0));out.append(m)
 m=torch.stack(out).detach().clone();assert sha(field_from(m,aff))==sha(o['field']);o.update(zone_mass=m,zone_afferents=aff)
def shape5(a,b,v):
 values={}
 for bits in range(32):
  m,f,p,h,e=[b if bits&(1<<i) else a for i in range(5)];field=field_from(m['zone_mass'],f['zone_afferents']);x=rebuild(field,p['pop'],h['prior'],e['E'],e['T'],a['onset'],a['fresh'] and b['fresh'],a['rate_scale']);values[bits]=float(x.double()@v.double())
 sh={}
 for j,k in enumerate(FACTORS):
  s=0.
  for n,m in values.items():
   if n&(1<<j):continue
   k0=n.bit_count();s+=math.factorial(k0)*math.factorial(4-k0)/math.factorial(5)*(values[n|(1<<j)]-m)
  sh[k]=s
 assert abs(sum(sh.values())-(values[31]-values[0]))<1e-8
 return dict(contributions=sh,all_margins=[values[i] for i in range(32)],delta=values[31]-values[0])

class MassObserver(Observer):
 def install(self,c):
  f=edit(Observer.install,[("recovered=recode(o);o['recode_error']","obs_mass_packet(o,frames);recovered=recode(o);o['recode_error']")],"nested-source-mass",dict(obs_mass_packet=packet));return f(self,c)
 def route(self,c,prompt,targets,case,mode):
  # The captured route row uses same baseline final checkpoint and training observation.
  def nested(o,ref,i):
   train=self.train[(self.boundary+1,case,i)];return dict(field_to_native=distance(o['field'],ref['field']),mass_to_native=distance(o['zone_mass'],ref['zone_mass']),afferents_to_native=distance(o['zone_afferents'],ref['zone_afferents']),field_to_train=distance(o['field'],train['field']),mass_to_train=distance(o['zone_mass'],train['zone_mass']),afferents_to_train=distance(o['zone_afferents'],train['zone_afferents']))
  f=edit(Observer.route,[("reference_ticks=len(ref['ticks'])))","reference_ticks=len(ref['ticks']),nested=obs_nested(o,ref,i)))")],"nested-route-mass",dict(obs_nested=nested));return f(self,c,prompt,targets,case,mode)
def run(a):
 def nested(a0,b,v,vals,ev,i,p,h):
  vals.update(winner_mass_distance=distance(a0['zone_mass'],b['zone_mass']),zone_afferent_distance=distance(a0['zone_afferents'],b['zone_afferents']),train_zone_mass=[float(x) for x in a0['zone_mass'].sum(0)],eval_zone_mass=[float(x) for x in b['zone_mass'].sum(0)],train_field_rebuilt=sha(field_from(a0['zone_mass'],a0['zone_afferents']))==sha(a0['field']),eval_field_rebuilt=sha(field_from(b['zone_mass'],b['zone_afferents']))==sha(b['field']))
  if a0['fresh'] and b['fresh'] and a0['zone_mass'].shape==b['zone_mass'].shape and (ev['margin']<0 or (i==0 and p==0 and h==0)):
   vals['nested_offline_shapley']=shape5(a0,b,v);s=vals['nested_offline_shapley'];assert abs(s['all_margins'][0]-vals['fixed_rival_train'])<1e-5 and abs(s['all_margins'][-1]-vals['fixed_rival_eval'])<1e-5
 f=edit(alignment_run,[("rows.append(vals)","obs_nested_pair(a0,b,v,vals,ev,i,p,h);rows.append(vals)")],"nested-physical-field",dict(Observer=MassObserver,obs_nested_pair=nested));r=f(a);r['nested_policy']='actual_same_tick_zone_winner_mass_times_afferent';return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--online',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(304,),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);a=p.parse_args();a.mode='direction'
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.online=a.online.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'mass_{a.seed}_{a.boundary}.json';f.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,r['physical_ticks'],r['SLL'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
