"""P07 audit via independent pinned shared-source subset receipt verifier."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v5'/'audit.py'
spec=importlib.util.spec_from_file_location('p05audit',src);a5=importlib.util.module_from_spec(spec);spec.loader.exec_module(a5)
SEEDS=(4091,4093);MODES=('raw','center','sham')
NAMES={4091:('Laura','David','Anna','John'),4093:('Emma','Paul','Sarah','Peter')}
a5.SEEDS=SEEDS
def verify(d,vocab):
 seed=d['seed'];mode=d['contrast_mode'];assert seed in SEEDS and mode in MODES and d['mode']=='compensated' and d['window']=='full'
 a5.NAMES=NAMES[seed]
 z=a5.verify(d,vocab);z['mode']=mode
 return z
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:r.append(verify(json.loads((a.raw/f'{seed}_{mode}.json').read_text()),vocab))
 out=dict(status='PROSPECTIVE_SHARED_SOURCE_CONTEXT_CONTRAST',release=False,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['updates']for z in r),native_free_calls=sum(z['free_calls']for z in r),arms=r)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'A_GATE',z['gate'],[(k,v['exact'],v['eventful'],v['partner_cosine_mean'])for k,v in z['panels'].items()if k in ('initial','A4','B0','A_after_B','B2')],z['credit'])
if __name__=='__main__':main()
