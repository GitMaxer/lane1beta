"""Public-only reconstruction of original Wave22 states required for Wave26 analysis."""
import argparse,hashlib,json
from pathlib import Path
import torch
from probe import clock,sha,PIN
from drift_run import state,train_native,local_panel,validate_state,save_donor,await_donor
from independent_run import edit,fc,rc
from layout import raw
from ziwago.organism.trainer_handoff import runtime_source_sha256
WORDS={193:('light','right'),194:('water','later')}
def build_cases(c,seed):
 v=c._id_to_token_raw;inv={raw(v,[i]):i for i in v if i!=c.eos_token_id};cases=[]
 for word in WORDS[seed]:
  b=(' '+word).encode();can=c.encode_text(word);assert raw(v,can)==b and len(can)==1
  splits=[(n,[inv[b[:n]],inv[b[n:]]]) for n in range(1,len(b)) if b[:n] in inv and b[n:] in inv]
  alt=splits[-1][1] if splits else [inv[bytes([x])] for x in b]
  assert alt!=can and raw(v,alt)==b
  cases.append(dict(word=word,canonical=can,alternative=alt,bytes_hex=b.hex()))
 strings=[bytes.fromhex(x['bytes_hex']) for x in cases]
 widths=[n for n in range(1,min(map(len,strings))) if len({b[-n:] for b in strings})==1 and all(b[:-n] in inv and b[-n:] in inv for b in strings)]
 if widths:
  n=max(widths)
  for case,b in zip(cases,strings):case['alternative']=[inv[b[:-n]],inv[b[-n:]]];case['common_suffix_hex']=b[-n:].hex()
 return cases,['emit ordered literal '+q['word'] for q in cases]
def setup_public(a,seed):
 f=edit(fc.run,[
 ("prior=json.loads((a.dir/f'qualified_{seed}_raw_shared_suffix.json').read_text())['result'];cases=prior['cases'];prompts=['emit direction '+s['word'] if seed==180 else 'emit ordered literal '+s['word'] for s in cases]",""),
 ("o,c=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id","o,c=setup(a,seed);cases,prompts=public_cases(c,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id")
 ],"rebuild-public-case",dict(public_cases=build_cases))
 g=edit(rc.setup,[
 ("out=a.dir;a.dir=a.prior","out=a.dir"),
 ("arc=json.loads((a.role_prior/f'role_{seed}.json').read_text())['result'];assert same(base,arc['base'])","arc=None;assert all(q['complete'] for q in base['free'])"),
 (";assert same(data[-1],arc['owners'][i])",""),
 (" and clock(c)==arc['training_ticks']","")
 ],"rebuild-public-role-bank",dict(base_run=f))
 return g(a,seed)
def run(a):
 published=json.loads((a.published/f'summary_seed{a.seed}.json').read_text())[f'drift_{a.seed}_{a.arm}']
 o,c,base,_,hf,owners,data,positions,wt=setup_public(a,a.seed);pre=state(c)
 assert pre==published['pre_state'],[(k,v,published['pre_state'][k]) for k,v in pre.items() if v!=published['pre_state'][k]]
 print('EXACT public pre state',a.seed,a.arm,pre['W'],flush=True)
 start=clock(c);tr=train_native(o,c,hf,owners,data,base,'factor',a.arm,4);post=state(c);tr_ticks=clock(c)-start
 assert post==published['post_state'],[(k,v,published['post_state'][k]) for k,v in post.items() if v!=published['post_state'][k]]
 print('EXACT public post state',a.seed,a.arm,post['W'],flush=True)
 l=c.spiking_language_loop;own=l.w_projector.detach().clone()
 if a.arm=='factor':
  dm=save_donor(a,c,post,a.seed,'factor');W=own
 else:
  W,dm=await_donor(a,c,post,a.seed,'factor');assert W is not None
 with torch.no_grad():l.w_projector.copy_(W)
 validate_state(state(c),post,dm['W'])
 rows=local_panel(o,c,hf,owners,data,positions,base,a.seed,'factor')
 validate_state(state(c),post,dm['W'])
 with torch.no_grad():l.w_projector.copy_(own)
 validate_state(state(c),post,post['W'])
 return dict(seed=a.seed,arm=a.arm,base=base,pre_state=pre,post_state=post,panels=[dict(donor='factor',donor_sha=dm['W'],queries=rows)],physical_ticks=base['physical_ticks']+wt+tr_ticks+sum(q['ticks'] for q in rows),sll=int(l.total_updates),exact_public_pre_post=True,source_digest=runtime_source_sha256())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--published',type=Path,required=True);p.add_argument('--seed',type=int,choices=(193,194),required=True);p.add_argument('--arm',choices=('factor','both_freeze','mesh_encoder_freeze'),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.dir=a.dir.resolve();a.published=a.published.resolve()
 r=run(a);f=a.dir/f'drift_{a.seed}_{a.arm}.json';f.write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.arm,r['physical_ticks'],r['sll'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
