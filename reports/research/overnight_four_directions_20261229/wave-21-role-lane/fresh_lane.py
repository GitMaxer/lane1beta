"""Fresh independent seed and new role fillers, non-shared second token."""
import argparse,inspect,json,textwrap
from pathlib import Path
import torch
import role_credit as rc
from role_credit import setup
from run import NAMES,HIST
from lane_run import panel,training_variant
from actual import probe
from probe import clock,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256
NAMES[192]=('Imani','Keiko','Soren','Luz','Tariq');HIST[192]=('the orchard opens','the station is quiet')

def fresh_setup(a,seed):
 s=textwrap.dedent(inspect.getsource(setup));a0="arc=json.loads((a.role_prior/f'role_{seed}.json').read_text())['result'];assert same(base,arc['base'])";assert s.count(a0)==1
 s=s.replace(a0,"arc=None;qualified=all(q['complete'] for q in base['free']);(a.dir/f'qualification_{seed}_{a.mode}.json').write_text(json.dumps(dict(source=PIN,result=base,eligible=qualified),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\\n');assert qualified,'unqualified_fresh_seed'")
 s=s.replace(";assert same(data[-1],arc['owners'][i])","")
 s=s.replace(" and clock(c)==arc['training_ticks']","")
 ns=dict(setup.__globals__);exec(compile(s,'<wave21-fresh-actual-role-bank>','exec'),ns);return ns['setup'](a,seed)

def evaluate(a):
 seed=192;mode=a.mode;o,c,base,arc,hf,owners,data,positions,writer_ticks=fresh_setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;assert len(set(x['alternative'][1] for x in base['cases']))==2
 before=panel(o,c,hf,owners,data,positions,base,seed,['off','factor'] if mode=='factor' else ['off'],'before');b=clock(c);t=training_variant(o,c,hf,owners,data,base,mode,a.waves);tr_ticks=clock(c)-b
 after=panel(o,c,hf,owners,data,positions,base,seed,['off','factor','factor_reverse'] if mode=='factor' else ['off','factor'],'after');controls=[]
 for x in base['cases']:
  for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):controls.append(probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],hist,False,max_tokens=5))
 return dict(seed=seed,mode=mode,fresh=True,base=base,owners=data,before=before,after=after,controls=controls,training=t,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+tr_ticks+sum(q['ticks'] for q in before+after+controls),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(before)+len(after)+len(controls),teacher_calls=base['teacher_calls'],writer_ticks=writer_ticks,role_training_ticks=tr_ticks)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--mode',choices=('off','factor'),required=True);p.add_argument('--waves',type=int,default=4);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);r=evaluate(a);(a.dir/f'lane_192_{a.mode}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
