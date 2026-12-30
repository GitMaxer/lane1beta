import json,sys,hashlib,collections
from pathlib import Path
import numpy as np
import panel as rp
from audit_feature_blocks import raw_feature,inverse,PANEL

def transform(x,phase,g,mode):
 if phase!='ONSET':return x.copy()
 a=x.copy();a[384:512]*=g;energy=float(a@a);base=float(x@x)
 if mode=='population':return a
 if mode=='uniform':return x*np.sqrt(energy/base)
 t=x[128:384];loss=base-energy;capacity=float(t@t)
 if loss>capacity+1e-12:return None
 a=x.copy();a[128:384]*=np.sqrt(max(0.,1-loss/max(capacity,1e-30)));return a

def run(p):
 raw=p.read_bytes();r=json.loads(raw);assert r['status']=='complete';out=[]
 for arm,a in r['arms'].items():
  if arm not in('raw','shared','typed','typed_sign'):continue
  rows={}
  for l in a['lessons']:
   for c in l['credit']:
    if c.get('local')is None or not c.get('native_updated'):continue
    z=c['local'];role='STOP'if c['target']==50256 else 'ONSET';rows[l['phase'],l['sid'],role]=(raw_feature(z),int(c['target']))
  outarm=[]
  for space in ('bound','physical_inverse'):
   for ga in(1,.25,0):
    for mode in('population','uniform','transition_sham'):
     stats=collections.defaultdict(lambda:dict(pairs=0,harm=0,help=0,zero=0,harm_abs_dot=0.,help_abs_dot=0.,unsupported=0))
     for (phase,sid,role),(x,t)in rows.items():
      if phase!='A':continue
      for (phase2,sid2,role2),(y,t2)in rows.items():
       if phase2!='B':continue
       same=t==t2;ctx=PANEL[sid].context.literal==PANEL[sid2].context.literal;k=(role,role2,'same_target'if same else'different_target','same_context'if ctx else'cross_context');d=stats[k];xq=transform(x if space=='bound'else inverse(x,sid,arm),role,ga,mode);yq=transform(y if space=='bound'else inverse(y,sid2,arm),role2,ga,mode)
       if xq is None or yq is None:d['unsupported']+=1;continue
       dot=float(xq@yq);signed=dot if same else -dot;d['pairs']+=1
       if signed<0:d['harm']+=1;d['harm_abs_dot']+=abs(dot)
       elif signed>0:d['help']+=1;d['help_abs_dot']+=abs(dot)
       else:d['zero']+=1
     outarm.append(dict(space=space,gain=ga,mode=mode,rows=[dict(old_phase=k[0],new_phase=k[1],target=k[2],context=k[3],**v)for k,v in sorted(stats.items())]))
  out.append(dict(arm=arm,rows=outarm,old_actual_positions=sum(k[0]=='A'for k in rows),new_actual_positions=sum(k[0]=='B'for k in rows)))
 return dict(seed=r['seed'],source=p.name,source_sha=hashlib.sha256(raw).hexdigest(),arms=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[run(Path(x))for x in sys.argv[2:]];p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
