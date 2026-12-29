"""Existing dormant morphology encoder: independent identity and type channels, detached diagnostic."""
import argparse,hashlib,json,statistics,collections
from pathlib import Path
import torch
from ziwago.core.sdr import MorphoSemanticCorticalEncoder
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.app import tokenizer
from ziwago.organism.trainer_handoff import runtime_source_sha256
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1)
tokenizer._init_bpe_worker(str(a.assets/'data/gpt2/vocab.json'),str(a.assets/'data/gpt2/merges.txt'))
v,m,c=tokenizer._worker_bpe_state()
def bpe(w):return tokenizer._bpe_encode_piece(' '+w,v,m,c)
# Fixed before evaluation; morphology relations, not synonym/semantic equivalence.
positive=[('walk','walked'),('walk','walking'),('jump','jumped'),('jump','jumping'),('cook','cooker'),('paint','painting'),('print','printer'),('study','studies'),('carry','carried'),('run','running'),('stop','stopped'),('dance','dancing'),('read','reader'),('happy','happier'),('kind','kindness'),('make','making')]
negative=[('walk','wall'),('jump','jungle'),('cook','cool'),('paint','pain'),('print','prince'),('study','student'),('carry','carrot'),('run','rung'),('stop','stone'),('dance','danger'),('read','ready'),('happy','happen'),('kind','king'),('make','makerel'),('cat','catch'),('car','care')]
# replace questionable constructed spelling with distinct real lexical near-neighbor
negative[13]=('make','male')
def score(a,b):
 return float(torch.dot(a,b)/(a.norm()*b.norm())) if a.norm() and b.norm() else 0.
def id_word(w):return int.from_bytes(hashlib.sha256(w.encode()).digest()[:4],'big')
morph=MorphoSemanticCorticalEncoder(seed=42)
def get(w,role=2,identity='word'):
 ids=bpe(w);i=id_word(w)if identity=='word'else ids[0] if identity=='head' else 1
 return morph.encode_word(w,token_id=i,role_id=role,learn=False)
def sdr(w):return ReadoutMath.compute_cortical_sdr2048(bpe(w),False)
rows=[]
for label,pairs in [('related',positive),('near_spelling_unrelated',negative)]:
 for x,y in pairs:
  a1,b1=get(x),get(y)
  rows.append({'group':label,'words':[x,y],'bpe_ids':[bpe(x),bpe(y)],'stem':[morph._extract_stem_and_affix(x),morph._extract_stem_and_affix(y)],
      'stock_bpe_sdr_cos':score(sdr(x),sdr(y)),'morph_full_cos':score(a1,b1),
      'morph_type_cos':score(a1[512:1280],b1[512:1280]),'morph_identity_cos':score(a1[1280:],b1[1280:]),
      'default_id_identity_cos':score(get(x,identity='default')[1280:],get(y,identity='default')[1280:])})
words=sorted({w for row in rows for w in row['words']})
role=[]
for w in words:
 a1,b1=get(w,0),get(w,1)
 role.append({'word':w,'identity_exact':bool(torch.equal(a1[1280:],b1[1280:])),'type_exact':bool(torch.equal(a1[512:1280],b1[512:1280])),'full_equal':bool(torch.equal(a1,b1)),'role_cos':score(a1[:512],b1[:512]),'active':[int(a1.sum()),int(b1.sum())]})
keys=['stock_bpe_sdr_cos','morph_full_cos','morph_type_cos','morph_identity_cos','default_id_identity_cos']
stats={g:{k:statistics.mean(row[k]for row in rows if row['group']==g)for k in keys}for g in ('related','near_spelling_unrelated')}
print(json.dumps({'runtime':runtime_source_sha256(),'pairs':rows,'group_means':stats,'role_cross':role,'words':len(words),'note':'detached existing module; synthetic hash identity, role provided only for invariance diagnostic; no role inference, no native generation'},indent=2))
