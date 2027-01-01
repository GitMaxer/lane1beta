"""Read-only actual native row / local projector audit. No fitted update.

Uses only observed old correct content and actual natural EOS rows as known
old targets. New immediate-EOS failure rows are not EOS learning targets.
No external answer lookup, no CAL qualification from two same-source cases.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256


def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha']
 return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape']).copy()


def tsha(t):return data_sha256(t)


def summarize(s,target=None,eos=50256):
 a=s.detach().cpu().numpy();top=int(np.argmax(a));other=int(np.argmax(np.where(np.arange(len(a))==eos,-np.inf,a)))
 out=dict(argmax=top,eos_score=float(a[eos]),best_non_eos=other,eos_margin=float(a[eos]-a[other]))
 if target is not None:
  comp=int(np.argmax(np.where(np.arange(len(a))==target,-np.inf,a)));out.update(observed_old_target=target,margin=float(a[target]-a[comp]),hard_competitor=comp)
 return out


def tokenizer_witness(cases,assets):
 from ziwago.app import tokenizer as t
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 from ziwago.cognition.memory.role_filler import ThetaGammaRoleFillerBinder
 vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt'
 t._init_bpe_worker(str(vp),str(mp));v,_,_=t._worker_bpe_state();inv={i:s for s,i in v.items()}
 class TokenOnly:
  CONTENT_STOP=Flat.CONTENT_STOP
  encode_text=Flat.encode_text
  clause_content_ids=Flat.clause_content_ids
  def decode_token(self,i):return bytes(t._GPT2_BYTE_DECODER[ch] for ch in inv[i]).decode('utf-8',errors='replace')
 owner=TokenOnly();binder=ThetaGammaRoleFillerBinder();out=[]
 for case in cases:
  prompt=case['test'];bindings=binder.extract_slot_bindings(prompt);canon=binder.rewrite_utterance_to_canonical_for_ca3(prompt,bindings);ids=owner.encode_text(canon)
  out.append(dict(source=case['id'],canonical=canon,token_ids=ids,pieces=[owner.decode_token(i) for i in ids],content_ids=owner.clause_content_ids(ids)))
 return dict(vocab_sha=sha256(vp.read_bytes()).hexdigest(),merges_sha=sha256(mp.read_bytes()).hexdigest(),fresh_binder_token_only=True,rows=out)


def run(path,a_path,b_path,assets):
 torch.set_num_threads(1);x=json.loads(path.read_text());A=torch.load(a_path,weights_only=False,map_location='cpu');B=torch.load(b_path,weights_only=False,map_location='cpu')
 WA=A['values']['w_projector'];WB=B['values']['w_projector'];assert WA.dtype==WB.dtype==torch.float32 and WA.shape==WB.shape==(516,50257) and A['token_sha']==B['token_sha']
 projectors={tsha(WA):WA,tsha(WB):WB};assert len(projectors)==2
 native_a=x['evaluations']['A_native']['actual_decoder_rows'];old=x['cases'][0]['id'];new=x['cases'][1]['id'];old_rows=[r for r in native_a if r['case_id']==old and r['completed_correct']]
 assert len(old_rows)==2 and old_rows[0]['position']==0 and old_rows[1]['position']==1 and old_rows[1]['native_learned_eos'] and old_rows[1]['native_selected']==50256 and all(r['eventful'] for r in old_rows)
 old_token=old_rows[0]['native_selected'];P=np.stack([unpack(r['decoder_input']).astype('f8') for r in old_rows]);u,s,v=np.linalg.svd(P,full_matrices=False);rank=int(np.sum(s>s[0]*1.e-12));Q=v[:rank]
 outputs={};first={};matched=0
 for label,record in x['evaluations'].items():
  rr=[]
  for r in record.get('actual_decoder_rows',[]):
   row=unpack(r['decoder_input']);t=torch.from_numpy(row);assert row.shape==(516,) and r['ordered_token_sha']==A['token_sha'] and r['exact_projector_scores']
   score=t@projectors[r['projector_sha']];assert tsha(score)==r['raw_scores_sha'];assert int(torch.argmax(score))==r['raw_argmax'];matched+=1
   target=old_token if r['case_id']==old and r['position']==0 else 50256 if r['case_id']==old and r['position']==1 and r['completed_correct'] and r['native_learned_eos'] else None
   da=t@WA;db=t@WB;v64=row.astype('f8');res=v64-(v64@Q.T)@Q
   q=dict(case_id=r['case_id'],position=r['position'],eventful=r['eventful'],completed_correct=r['completed_correct'],row_sha=r['decoder_input']['sha'],row_norm=float(np.linalg.norm(v64)),protected_null_norm=float(np.linalg.norm(res)),actual_projector_sha=r['projector_sha'],actual=summarize(score,target),A_on_fixed_row=summarize(da,target),B_on_fixed_row=summarize(db,target))
   rr.append(q)
   if r['position']==0:first[label,r['case_id']]=v64
  if rr:outputs[label]=rr
 # Same-state reciprocal projector-only comparisons; rows prior to first token
 # are actual independently captured, not synthesized from the alternate W.
 pairs=[]
 for orig,swap in (('A_native','A_rest_B_projector'),('B_native','B_rest_A_projector')):
  for name in (old,new):
   if (orig,name) in first and (swap,name) in first:
    a,b=first[orig,name],first[swap,name];pairs.append(dict(orig=orig,swap=swap,source=name,exact=bool(np.array_equal(a,b)),difference_norm=float(np.linalg.norm(a-b))))
 source_pairs=[];cleanup_pairs=[]
 for label,record in x['evaluations'].items():
  rows=record.get('cleanup',[])
  if len(rows)==2:
   a,b=rows;unpack(a['raw']);unpack(b['raw']);unpack(a['selected']);unpack(b['selected'])
   cleanup_pairs.append(dict(label=label,raw_exact=a['raw']==b['raw'],selected_exact=a['selected']==b['selected'],raw_sha=a['raw']['sha'],selected_sha=a['selected']['sha'],indices=[a['idx'],b['idx']],admitted=[a['admitted'],b['admitted']]))
 for label in outputs:
  if (label,old) in first and (label,new) in first:
   a,b=first[label,old],first[label,new];d=a-b;source_pairs.append(dict(label=label,exact=bool(np.array_equal(a,b)),difference_norm=float(np.linalg.norm(d)),protected_null_difference_norm=float(np.linalg.norm(d-(d@Q.T)@Q)),rank=int(np.linalg.matrix_rank(np.stack((a,b))))))
 # Static minimum-Frobenius equalities restore A scores on actual A old rows
 # starting from B projector. Chunked; no full candidate matrix or write.
 full2=0.;repair2=0.;max_eq=0.;fp32_eq=0.;fp32_repair2=0.;max_old_delta=0.
 for start in range(0,50257,2048):
  aa=WA[:,start:start+2048].numpy().astype('f8');bb=WB[:,start:start+2048].numpy().astype('f8');d=aa-bb;row_component=Q@d;repair=Q.T@row_component
  full2+=float(np.sum(d*d));repair2+=float(np.sum(row_component*row_component));max_old_delta=max(max_old_delta,float(np.max(abs(P@d))))
  max_eq=max(max_eq,float(np.max(abs(P@(bb+repair-aa)))))
  represented=(bb+repair).astype('f4').astype('f8');fp32_eq=max(fp32_eq,float(np.max(abs(P@(represented-aa)))));fp32_repair2+=float(np.sum((represented-bb)**2))
 return dict(seed=x['seed'],scope='read-only actual captured decoder_input rows + local projector snapshots; fixed-row algebra only; no source-disjoint CAL, no qualified update',archive_sha=sha256(path.read_bytes()).hexdigest(),projector_sha=[tsha(WA),tsha(WB)],exact_native_ordered_score_receipts=matched,old_source=old,new_source=new,old_known_token=old_token,eos=50256,old_protected_rank=rank,old_singular=list(map(float,s)),evaluations=outputs,reciprocal_first_row_pairs=pairs,same_state_source_pairs=source_pairs,ca3_cleanup_pairs=cleanup_pairs,tokenizer_witness=tokenizer_witness(x['cases'],assets),static_A_score_restoration_from_B=dict(full_delta_norm=math.sqrt(full2),minimum_repair_norm=math.sqrt(repair2),repair_fraction_squared=repair2/full2,max_original_score_change=max_old_delta,max_real_equality_residual=max_eq,represented_fp32_repair_norm=math.sqrt(fp32_repair2),max_fp32_score_residual=fp32_eq),cal_status='not available: only two observed source identities, one successful native acquisition')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rows',type=Path,required=True);p.add_argument('--a',type=Path,required=True);p.add_argument('--b',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);a=p.parse_args();r=run(a.rows,a.a,a.b,a.assets);a.out.write_text(json.dumps(r,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in r.items() if k!='evaluations'},indent=2))
