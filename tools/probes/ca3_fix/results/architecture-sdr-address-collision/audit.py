"""Detached exhaustive actual CA3 SDR address collision audit; no model training."""
import argparse,collections,hashlib,json,random,time,math
from pathlib import Path
import torch
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.word_address import word_addresses
from ziwago.organism.trainer_handoff import runtime_source_sha256
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1)
vocab=json.load(open(a.assets/'data/gpt2/vocab.json'));inv={i:s for s,i in vocab.items()}
assert sorted(inv)==list(range(50257))
def old(i):return tuple(ReadoutMath.compute_cortical_sdr2048([i],False).nonzero().flatten().tolist())
def new(i):
 # Stable independent mixed positions; exactly three unique bits; no changing IDs.
 raw=str(i).encode('ascii');r=[]
 for j in range(3):
  b=int.from_bytes(hashlib.blake2b(raw+bytes([j]),digest_size=8,person=b'CA3-address-v1').digest(),'little')%2048
  while b in r:b=(b+1)%2048
  r.append(b)
 return tuple(sorted(r))
def table(ids,f):
 t=time.perf_counter();out={i:f(i) for i in ids};d=time.perf_counter()-t
 groups=collections.defaultdict(list)
 for i,b in out.items():groups[b].append(i)
 counts=collections.Counter(map(len,groups.values()))
 return out,{'ids':len(out),'distinct_patterns':len(groups),'collision_groups':sum(len(v)>1 for v in groups.values()),'colliding_ids':sum(len(v)for v in groups.values()if len(v)>1),'exact_collision_pairs':sum(len(v)*(len(v)-1)//2 for v in groups.values()),'group_size_histogram':dict(counts),'active_count_histogram':dict(collections.Counter(map(len,out.values()))),'seconds':d,'example_aliases':[v[:6]for v in groups.values()if len(v)>1][:10]}
ids=range(len(inv));o,om=table(ids,old);n,nm=table(ids,new)
assert all(o[i]==o[i%2048] for i in ids)
# Fixed random pairs, same sampling across methods, distinguish any-bit from entire-code collision.
rng=random.Random(292026);pairs=[tuple(rng.sample(ids,2))for _ in range(100000)]
def overlaps(tbl):return dict(collections.Counter(len(set(tbl[i])&set(tbl[j]))for i,j in pairs))
# Compare existing implementation for addresses formed by actual publicly tokenized word pieces, not an external corpus.
words=['walk','walked','walking','walks','run','running','study','studies','studyed','play','player','teach','teacher','happy','happier','make','making','stop','stopped','carry','carried','create','creation','kind','kindness','cat','catch','rat','rate','car','care','read','ready','ring','bring','Alice','Bob','David','Mary','not','no','never','red','tan','blue','pink','book','lamp','gift','giver','recipient','received','gave','Alice Bob','Bob Alice']
wa={w:word_addresses(w) for w in words}
word_ids=sorted({i for a in wa.values()for i in a});wo,wom=table(word_ids,old);wn,wnm=table(word_ids,new)
examples=[{'ids':[i,i+2048],'bpe_pieces':[inv[i],inv[i+2048]],'actual_bits':o[i],'mixed_bits':[n[i],n[i+2048]]}for i in (0,10,89,2266,4171,11398,25706)]
print(json.dumps({'runtime':runtime_source_sha256(),'n_bits':2048,'stock':om,'mixed':nm,'random_pairs':len(pairs),'stock_pair_overlap':overlaps(o),'mixed_pair_overlap':overlaps(n),'stock_word':wom,'mixed_word':wnm,'examples':examples,'words':wa,'method':'detached exact native single-address calls, no physical rollout; new address prototype only'},indent=2))
