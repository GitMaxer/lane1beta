import argparse,json,random,ast
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from ..purple_vsa2_source_span_plan_p266.actual import VALUES,TEMPLATES,MANUAL,ASSETS
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from .memory import ObservedMemory
from ziwago.app import tokenizer as t
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
HELD=("Describe the {} for a sample marked {}.","In this record the {} value is {}. Report it.")
# Purely source contrasts; unknown code is external probe, not teaching.
UNKNOWNS=('mavik','zolpa','nerik','dovra','pulik','tazev','olnik','gevor','fexil','rubek','sovik','tevra','xorek','vazek','nuvik','pelvo','kasiv','lomir','derav','belix')
SEEDS=(2191,2197,2203)
def norm(v):
 n=float(np.linalg.norm(v));return v/max(n,1e-12)
def sparse_norm(c):
 n=max(sum(v*v for v in c.values())**.5,1e-12);return {k:v/n for k,v in c.items()}
def score(a,b):
 if isinstance(a,dict):return sum(v*b.get(k,0.) for k,v in a.items())
 return float(a@b)
def evaluate(f,examples,unknowns,reversals):
 by={};held=[]
 for name,value,form,text in examples:
  v=f(text)
  if form<2:by.setdefault(name,{}).setdefault(value,[]).append(v)
  else:held.append((name,value,v))
 margins=[];good=0
 for name,value,q in held:
  scores={k:max(score(q,x) for x in vs) for k,vs in by[name].items()};other=max(v for k,v in scores.items() if k!=value);margin=scores[value]-other;margins.append(margin);good+=int(margin>1e-9)
 novelty=[]
 for name,text in unknowns:
  q=f(text);novelty.append(max(score(q,v) for vs in by[name].values() for v in vs))
 reverse=[score(f(a),f(b)) for _,a,b in reversals]
 return dict(correct=good,total=len(held),margin_min=float(min(margins)),margin_median=float(np.median(margins)),unknown_max=float(max(novelty)),unknown_median=float(np.median(novelty)),reverse_cos=reverse,reverse_exact=int(sum(x>=1-1e-7 for x in reverse)))
def run(core,torch,checkpoint,root):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 restore();clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));vocab,merges,cache=t._worker_bpe_state();token_pin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();stop=core.CONTENT_STOP;pstrip=" .,!?;:'()[]{}"+chr(34)
 # Distinguish duplicate category names (e.g. code) without using query labels in encoder.
 examples=[];unknown=[]
 for i,(category,a,b) in enumerate(VALUES):
  group=str(i)+':'+category
  for value in (a,b):
   for form,template in enumerate(TEMPLATES+HELD):examples.append((group,value,form,template.format(category,value)))
  unknown.append((group,HELD[0].format(category,UNKNOWNS[i])))
 reversals=[x for x in MANUAL if x[0] in ('order','direction','scope','negation')];texts=sorted(set([r[3] for r in examples]+[x[1] for x in unknown]+[z for _,a,b in reversals for z in (a,b)]));plans={};bank={}
 for text in texts:
  ids=tuple(core.encode_text(text));plan=make_plan(text,token_pin,t._GPT2_PAT.findall,lambda x:t._bpe_encode_piece(x,vocab,merges,cache),ids,stop);plans[text]=plan
  for i in ids:
   if i not in bank:bank[i]=core.get_vec64(i).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
 assert clock==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));restore()
 memory=ObservedMemory('P272-owner11867',token_pin,t._GPT2_PAT.findall,lambda x:t._bpe_encode_piece(x,vocab,merges,cache),stop)
 for _,_,form,text in examples:
  if form<2:memory.observe(text,plans[text].ids,plans[text])
 view=memory.view();assert view.count==80 and memory.recognizes(view);before_view=view.digest
 for _,_,form,text in examples:
  if form<2:assert not memory.observe(text,plans[text].ids,plans[text])
 assert memory.recognizes(view)
 # Native analog formula before _transmit_temporal_vector, not a physical readout.
 ach_stop={"the","a","an","to","of","in","on","is","are","was","were","and","or","for","with","that","this","it","do","can","you","what","how","why","where","when","who","tell","me","about"}
 decoded={i:core.decode_token(i).strip(pstrip).lower() for i in bank};restore()
 def native(text,n):
  ids=plans[text].ids
  if n:ids=tuple(i for i in ids if len(decoded[i])>=n and decoded[i] not in stop) or ids
  return norm(sum(bank[i]*(3.5*(1+.15*j/max(1,len(ids))) if len(decoded[i])>=4 and decoded[i] not in ach_stop else .25) for j,i in enumerate(ids)))
 def atoms(text,adaptive=False):return [(s.raw.strip(),s.ids,(1. if s.content_hint else .25)*(view.weight(s.raw.strip()) if adaptive else 1.)) for s in plans[text].spans if s.lexical]
 def span64(text,adaptive=False):return norm(sum(norm(np.mean([bank[i] for i in ids],axis=0))*w for _,ids,w in atoms(text,adaptive)))
 def sparse(text,adaptive=False):
  a=atoms(text,adaptive);u=Counter();e=Counter()
  for k,_,w in a:u[(b'u',k)]+=w
  for (x,_,wx),(y,_,wy) in zip(a,a[1:]):e[(b'e',x,y)]+=min(wx,wy)
  un=sparse_norm(u);en=sparse_norm(e);return {**{k:v*np.sqrt(.75) for k,v in un.items()},**{k:v*.5 for k,v in en.items()}}
 def hdc_factory(D,seed):
  codes={}
  def atom(k):
   if k not in codes:
    rng=np.random.default_rng(int.from_bytes(sha256(seed.to_bytes(4,'little')+k).digest()[:8],'little'));codes[k]=rng.choice(np.array([-1.,1.],dtype=np.float32),D)
   return codes[k]
  def f(text):
   a=atoms(text);u=norm(sum(atom(k)*w for k,_,w in a));e=norm(sum(np.roll(atom(x),1)*atom(y)*min(wx,wy) for (x,_,wx),(y,_,wy) in zip(a,a[1:])));return np.concatenate((u*np.sqrt(.75),e*.5))
  return f
 modes={'native_len4':lambda s:native(s,4),'native_len3':lambda s:native(s,3),'native_all':lambda s:native(s,0),'span64':span64,'exact_sparse':sparse,'observed_span64':lambda s:span64(s,True),'observed_sparse':lambda s:sparse(s,True)};results={k:evaluate(f,examples,unknown,reversals) for k,f in modes.items()}
 for D in (128,256): # two independent planes, total D=256/512
  for seed in SEEDS:results[f'map{2*D}_{seed}']=evaluate(hdc_factory(D,seed),examples,unknown,reversals)
 assert memory.recognizes(view) and view.digest==before_view
 return dict(pin=pin,source_memory_documents=view.count,source_memory_digest=view.digest,source_memory_atom_count=len(view.frequencies),real_token_vectors=len(bank),source_count=len(texts),evaluations=results,physical_ticks=0)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert Path(ziwago.__file__).resolve().parents[1]==a.assets.resolve();runtime=runtime_package_sha256(a.assets);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.assets);a.out.write_text(json.dumps(dict(scope='P272_observed_source_salience',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n');print({k:v['correct'] for k,v in r['evaluations'].items()},flush=True)
 finally:core.close()
if __name__=='__main__':main()
