"""Actual HKB append/requalification and native VSA-BPE lexical-code audit.
Fixed offline context pole fixture, no real physical trajectory or mutation.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.app import tokenizer as t
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.core.sdr import CompositionalVSABPEEncoder
from experiments.knowledge_core_unification.yellow.y452.lexical_spans import LexicalTokenizer
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,record
from experiments.knowledge_core_unification.hkb.superposition import Memory
if __package__:
 from .append_chart import start,append,transmit,encoder_pin
else:
 from append_chart import start,append,transmit,encoder_pin

class TokenCore:
 CONTENT_STOP=Flat.CONTENT_STOP
 encode_text=Flat.encode_text

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 vp=a.assets/'data/gpt2/vocab.json';mp=a.assets/'data/gpt2/merges.txt';t._init_bpe_worker(str(vp),str(mp));v,_,_=t._worker_bpe_state();core=TokenCore();core.vsa_encoder=CompositionalVSABPEEncoder(str(vp),str(mp),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=46401)
 lex=LexicalTokenizer({i:s for s,i in v.items()},t._GPT2_BYTE_DECODER,Flat.CONTENT_STOP,asset_sha=(sha256(vp.read_bytes()).hexdigest(),sha256(mp.read_bytes()).hexdigest()));enc=encoder_pin(core)
 w=world(46401,12,reserved=('future-77',));m=Memory.acquire(w.body,('sense',),seed=46401);c=start(core,lex,m);names=sorted(w.states);key=lambda name:(*HOME,'sense','agent',name,'patient')
 pole=np.random.default_rng(42).normal(size=64).astype('f4');c=append(c,core,lex,m,key(names[0]));c=append(c,core,lex,m,key(names[1]));old=c;before=[transmit(c,core,lex,m,'Read source '+n,key(n),pole) for n in names[:2]]
 refused=False
 try:append(c,core,lex,m,key('future-77'))
 except ValueError:refused=True
 assert refused
 record(w.body,'actual-future','future-77',{8:(1.,0.,0.),17:(0.,1.,0.)});m2=m.refresh();c=append(c,core,lex,m2,key('future-77'));after=[transmit(c,core,lex,m2,'Read source '+n,key(n),pole) for n in names[:2]]
 receipt=[]
 for i,(a0,a1) in enumerate(zip(old.entries,c.entries)):
  receipt.append(dict(address=a0.address,code_bytes_equal=a0.code64==a1.code64,latent_bytes_equal=a0.latent==a1.latent,fact_sha_equal=a0.fact_sha==a1.fact_sha,recovered_packet_hash_equal=a0.qualified.packet.h_sha==a1.qualified.packet.h_sha,recovery_drift=a1.recovery_drift,source_pin_equal=a0.qualified.packet.source_pin==a1.qualified.packet.source_pin,cue_bytes_equal=before[i][0].tobytes()==after[i][0].tobytes(),context_sha_equal=before[i][1]['context_sha']==after[i][1]['context_sha']))
 failures=[]
 for name in names[2:]:
  try:c=append(c,core,lex,m2,key(name))
  except ValueError as ex:failures.append(dict(name=name,reason=str(ex)))
 Q=np.stack([r.vector() for r in c.entries],1);final=[transmit(c,core,lex,m2,'Read source '+n,key(n),pole) for n in names[:2]]
 out=dict(scope='actual HKB and repository VSA-BPE lexical code; fixed offline pole, no organism tick or native writes',seed=46401,partition_sha=c.partition.digest,source_dim=c.partition.source_dim,encoder_unchanged=encoder_pin(core)==enc,prior_generation=old.generation,current_generation=m2.generation,reserved_refused_before_observed=refused,append_receipts=receipt,entries=len(c.entries),failures=failures,orthogonality_error=float(np.max(abs(Q.T@Q-np.eye(len(c.entries))))),context_leak=float(np.max(abs(c.partition.context.T@Q))),final_old_cues_exact=[final[i][0].tobytes()==before[i][0].tobytes() for i in range(2)])
 a.out.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
