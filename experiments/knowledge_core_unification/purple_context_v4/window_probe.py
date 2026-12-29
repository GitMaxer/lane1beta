"""Existing native full-span/recovery qualification with P04a compensation."""
import argparse,json
from pathlib import Path
import run as p4
p2=p4.p2
SOURCE={4061:(('Olga','giver',('Denis','Ines','Marek')),('Anton','receiver',('Rita','Nils','Oleg'))),4063:(('Petra','giver',('Ivan','Edda','Lars')),('Niko','receiver',('Cleo','Sven','Vera')))}
TEACHER={4061:(('purple','olive','tan'),('yellow','blue','cream')),4063:(('bronze','pink','navy'),('gold','maroon','rust'))}
# Use only exact one-BPE colors; "maroon" is multi-BPE in pinned vocabulary.
TEACHER[4063]=(('bronze','pink','navy'),('gold','gray','rust'))
p4.SOURCE.update(SOURCE);p4.TEACHER.update(TEACHER);p2.SOURCE.update(SOURCE);p2.TEACHER.update(TEACHER)
MODES=('adaptive','full','recover')
def run(seed,assets,mode,smoke=False):
 original=p2.Flat;tele=dict(train=[],free=[])
 def factory(*args,**kw):
  c=original(*args,**kw)
  cfg=c.life.cfg
  assert not cfg.language_full_window
  cfg.language_full_window=mode!='adaptive';cfg.validate_controls()
  rec=int(mode=='recover');tele.update(full=cfg.language_full_window,ticks_per_token=int(cfg.ticks_per_token),recovery_cap=rec)
  t=c.train_wave_with_neuromodulator_reward;g=c.pure_neural_generate_response
  def train(*a,**kw):
   assert kw.get('mesh_recovery_extra_windows',0)==0
   kw['mesh_recovery_extra_windows']=rec
   z=t(*a,**kw)
   tele['train'].append(dict(extra=int(z.get('spiking_recovery_extra_windows',0)),recovered=int(z.get('spiking_recovered_tokens',0)),updates=int(z['spiking_token_updates'])))
   return z
  def gen(*a,**kw):
   assert kw.get('mesh_recovery_extra_windows',0)==0
   kw['mesh_recovery_extra_windows']=rec
   z=g(*a,**kw);d=z['mesh_recovery']
   tele['free'].append(dict(extra=int(d['extra_windows_used']),extra_ticks=int(d['extra_ticks_used']),executed=bool(d['executed'])))
   return z
  c.train_wave_with_neuromodulator_reward=train;c.pure_neural_generate_response=gen
  return c
 with p2.hook(p2,'Flat',factory):
  result=p4.run(seed,assets,'compensated',smoke)
 result['window_mode']=mode;result['native_window']=tele
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SOURCE,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode,a.smoke);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),d['native_window'],flush=True)
