"""Actual BPE and fixed geometry/teacher budget prospective tests, no owner."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from ziwago.app import tokenizer
import source_property as sp
import panel_property as pp
import run_property as rr
def req(v,m):
 if not v:raise RuntimeError(m)
def run(repo,assets):
 rr.verify_donor();torch,*_=rr.g11.rn.ar.source(repo.resolve(),assets.resolve());rr.fresh_panel()
 tokenizer._init_bpe_worker(str(assets/'data/gpt2/vocab.json'),str(assets/'data/gpt2/merges.txt'))
 vocab,merges,cache=tokenizer._worker_bpe_state();rev={i:t for t,i in vocab.items()}
 def encode(s):return [i for piece in tokenizer._GPT2_PAT.findall(' '+s.strip())for i in tokenizer._bpe_encode_piece(piece,vocab,merges,cache)]
 def pieces(ids):return [bytes(tokenizer._GPT2_BYTE_DECODER[c]for c in rev[i])for i in ids]
 S,R=pp.inventory();rows=[]
 for s,r in zip(S,R):
  ids=encode(s.prompt);out=encode(r['response']);req(b''.join(pieces(out))==b' '+r['response'].encode(),'actual singleton BPE surface')
  w=sp.witnessed(s,ids,pieces(ids));rows.append(dict(r,prompt_ids=ids,response_ids=out,source_witness=w,raw_sha=s.digest))
 rr.frozen_validate(rows)
 for split in pp.STRATA:
  for direction,labels in (('A_to_B',sp.SYMBOLS),('B_to_A',sp.VALUES)):
   a=[r for r in rows if r['split']==split and r['direction']==direction]
   req(len(a)==8 and collections.Counter(r['response']for r in a)=={k:2 for k in labels},'balanced hidden targets in each direction/split')
   for role in sp.ROLES:
    z=[r for r in a if r['role']==role];req(len(z)==4 and {r['response']for r in z}==set(labels)and collections.Counter(r['context']for r in z)=={'Dawn':2,'Night':2},'balanced role/context/label')
 for direction,values in (('A_to_B',sp.VALUES),('B_to_A',sp.SYMBOLS)):
  for value in values:
   z=[r for r in rows if r['direction']==direction and r['value']==value]
   req(len(z)==4 and len({r['response']for r in z})==2,'same visible property opposite role hidden alternatives')
   for role in sp.ROLES:
    a=[r for r in z if r['role']==role];req(len(a)==2 and len({r['response']for r in a})==1 and {r['variant']for r in a}=={0,1}and {r['context']for r in a}==set(sp.CONTEXTS),'held crossed context+grammar same hidden relation')
   req(all(len({r['context']for r in z if r['split']==s})==2 for s in pp.STRATA),'no context imbalance per observed value')
 schedules=[[r['key']for r in pp.schedule(rows,w)]for w in (1,2,3)];req(all(len(set(x))==16 for x in schedules),'all train source once per wave')
 keys={sp.source_key(s)for s in S};req(len(keys)==16,'sixteen source-only typed keys')
 rng=np.random.default_rng(4117001);tests=[];anchors={}
 for key in sorted(keys):
  a=sp.anchor(key,'typed_cue');d=sp.anchor(key,'deranged_cue_sham')
  dim=key[0][-1];off=slice(40,64)if dim=='A'else slice(16,40)
  req(np.count_nonzero(a[off])==np.count_nonzero(d[off])==0 and not np.array_equal(a,d) and abs(np.linalg.norm(a)-1)<1e-12,'typed candidate and derangement opposite property block zeros and actual different')
  anchors[repr(key)]={'typed_sha':hashlib.sha256(a.tobytes()).hexdigest(),'deranged_sha':hashlib.sha256(d.tobytes()).hexdigest()}
  for j in range(4):
   q=torch.from_numpy(rng.normal(size=64).astype(np.float32));samples=[]
   for mode in sp.MODES:
    delivered,m=sp.transport(q,key,mode);samples.append(dict(mode=mode,**m))
   tests.append(dict(key=key,index=j,samples=samples))
 # Numeric geometry source-only smooth relation should be closer for near
 # values on same role than endpoint. Report measured, no efficacy claim.
 a=[sp.anchor(('observed_property_A','inner',v),'typed_cue')for v in sp.VALUES]
 near=float(a[0]@a[1]);far=float(a[0]@a[-1]);pairs=sorted((abs(int(sp.VALUES[i])-int(sp.VALUES[j])),float(a[i]@a[j]))for i in range(4)for j in range(i+1,4));req(all(x[0]<y[0] and x[1]>y[1] for x,y in zip(pairs,pairs[1:])),'actual numeric block ordering preserves measured distance')
 return dict(seed=pp.SEED,source_rows=rows,teacher_schedule=schedules,owner_allocated=False,actual_BPE_hidden_rosters_absent=True,planned_dose=dict(waves=3,lessons_per_wave=16,planned_teacher_positions_per_arm=96,planned_teacher_ticks_per_arm=480),geometry_checks=tests,anchor_hashes=anchors,source_only_numeric_cosine_examples=dict(near=near,far=far,all_pairs=pairs),runtime=rr.g11.rn.ar.RUNTIME,pins={m.__name__:sha for m,sha in rr.g11.PINS.items()},torch=torch.__version__,cuda_available=torch.cuda.is_available())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=run(a.repo,a.assets)
 with a.out.open('x')as f:json.dump(d,f,sort_keys=True,indent=2,allow_nan=False)
 print('PASS 32 fixed BPE sources, hidden counterpart absent, balanced reciprocal role links, 3×16 fixed teacher lessons, 256 detached geometry arm checks, exact donor panel clone; no owner')
