#!/usr/bin/env python3
"""Independent actual context transport causal/retention diagnostic, no owner."""
import argparse,collections,hashlib,json,base64
from pathlib import Path
import numpy as np
from onset_source import canon,sha,require

def arr(x):
 b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);require(sha(b)==x['sha256']and np.isfinite(a).all(),'exact actual tensor');return a

def cos(a,b):
 n=float(np.linalg.norm(a)*np.linalg.norm(b));return float(np.clip(np.dot(a.reshape(-1),b.reshape(-1))/n,-1,1))if n>1e-12 else None

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();raw=collections.defaultdict(dict);inv=[];start=None;acq=None;terminal=None
 with a.raw.open('rb')as f:
  for line in f:
   h.update(line);r=json.loads(line);st=r['stage']
   if st=='start':start=r
   if st=='acquired_rows':acq=r
   if st=='score_inventory':inv.append(r)
   if st=='terminal':terminal=r
   if st=='panel':raw[r['arm']][r['key']]=r
 require(terminal and terminal['status']=='COMPLETE','actual complete native terminal');cases={r['key']:r for r in start['cases']};rows={r['row']:r for r in acq['rows']};vocab=acq['active_tokens'];require(len(inv)==12,'actual live native score inventory')
 inventory=[]
 for r in inv:
  x=arr(r['scores']);target=rows[r['row']]['trace'][0];i=vocab.index(target);inventory.append(dict(source=r['source'],partition=r['partition'],actual_apical_argmax=vocab[int(x.argmax())],strict_correct=float(x[i]-np.max(np.delete(x,i)))>0,actual_target_gap=float(x[i]-np.max(np.delete(x,i))),actual_score_span=float(x.max()-x.min()),actual_context_norm=float(np.linalg.norm(arr(r['context'])))))
 base=raw['no_replay_typed'];require(len(base)==24,'actual baseline panel');out={};summ={}
 for arm,z in raw.items():
  require(set(z)==set(base),'actual complete same-source panel');rr=[]
  for k,r in z.items():
   b=base[k];c=cases[k];target=r['expected'][0];q=[x for x in r['transport']if x['stage']=='g14_context_return'];native=[x for x in r['transport']if x['stage']=='g14_actual_native_onset'];fused=[x for x in r['transport']if x['stage']=='g14_fused_transport'];require(len(q)==len(native)==len(fused)==1,'actual one source context/fused/read');q,native,fused=q[0],native[0],fused[0];b0=next(x for x in b['transport']if x['stage']=='g14_fused_transport');src=arr(q['source_cue']);stock=arr(q['stock_context']);returned=arr(q['returned_context']);fs=arr(fused['actual_fused_input']);bf=arr(b0['actual_fused_input']);sc=r['ranks'][0];v=base64.b64decode(sc['score_f32_b64'],validate=True);require(sha(v)==sc['score_f32_sha256'],'actual full score hash');score=np.frombuffer(v,dtype='<f4');require(score.size==50257,'actual full vocal');target_gap=float(score[target]-max(np.delete(score,target)));actual=r['actual'];phys=[x for x in r['events']if x['stage']=='physical'];bphys=[x for x in b['events']if x['stage']=='physical'];dc=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0];bdc=[x for x in b['events']if x['stage']=='decoder_component'and x['pos']==0];
   rr.append(dict(source=k,partition=c['partition'],split=c['split'],group=c['group'],pair=c['pair'],exact=r['exact'],baseline_exact=b['exact'],immediate_EOS=actual['immediate_eos'],content_then_EOS=bool(actual['learned_eos']and not actual['immediate_eos']),learned_EOS=actual['learned_eos'],first_decision=actual['decision_ids'][0]if actual['decision_ids']else None,decision_equal=actual['decision_ids']==b['actual']['decision_ids'],full_score_equal=[x['score_f32_sha256']for x in r['ranks']]==[x['score_f32_sha256']for x in b['ranks']],first_score_equal=sc['score_f32_sha256']==b['ranks'][0]['score_f32_sha256'],physical_equal=phys==bphys,prep_physical_equal=[x for x in phys if x['prep']]==[x for x in bphys if x['prep']],first_read_equal=bool(dc and bdc and dc[0]['read']['sha256']==bdc[0]['read']['sha256']),actual_ca3_norm=native['actual_ca3_norm'],actual_resonance=native['actual_resonance'],source_context_cos=cos(src,returned),stock_context_cos=cos(stock,returned),fused_to_baseline_cos=cos(fs,bf),alpha=q['alpha'],angle=q['angle'],context_norm=q['norm'],full_target_gap=target_gap,transport_status=q['status'],context_sha=q['returned_context']['sha256'],source_cue_sha=q['source_cue']['sha256'],fused_sha=fused['actual_fused_input']['sha256'],ticks=actual['physical_ticks']))
  out[arm]=rr;summ[arm]={}
  for part in ('fit','cal','held','all'):
   v=[x for x in rr if part=='all'or x['partition']==part];summ[arm][part]=dict(n=len(v),exact=sum(x['exact']for x in v),old_retained=sum(x['baseline_exact']and x['exact']for x in v),old_lost=sum(x['baseline_exact']and not x['exact']for x in v),new_exact=sum(not x['baseline_exact']and x['exact']for x in v),immediate_EOS=sum(x['immediate_EOS']for x in v),content_then_EOS=sum(x['content_then_EOS']for x in v),equal_full_scores=sum(x['full_score_equal']for x in v),equal_physical=sum(x['physical_equal']for x in v),equal_prep=sum(x['prep_physical_equal']for x in v),equal_first_read=sum(x['first_read_equal']for x in v),medians={j:float(np.median([x[j]for x in v if x[j]is not None]))if any(x[j]is not None for x in v)else None for j in ('actual_ca3_norm','source_context_cos','stock_context_cos','fused_to_baseline_cos','alpha','angle','context_norm','full_target_gap')})
 # Causal own vs source-deranged at actual same angle/norm, score and physical route.
 a0={x['source']:x for x in out['residual_cal']};d0={x['source']:x for x in out['residual_deranged']};require(set(a0)==set(d0),'paired source residual controls');match=[]
 for k,x in a0.items():
  y=d0[k];ok=x['transport_status']==y['transport_status']=='source_preserving_residual'and abs(x['angle']-y['angle'])<2e-6 and abs(x['context_norm']-y['context_norm'])<2e-6 and x['source_cue_sha']==y['source_cue_sha'];match.append(dict(source=k,matched=ok,own_exact=x['exact'],deranged_exact=y['exact'],fused_distinct=x['fused_sha']!=y['fused_sha'],own_first=x['first_decision'],deranged_first=y['first_decision']))
 a.out.write_text(canon(dict(raw_sha256=h.hexdigest(),actual_intermediate_score_inventory=inventory,arms=summ,source_matched_residual=match,rows=out,claim_boundary='source-specific actual native onset context only; hidden teacher in preexisting native writer, no new relation learning here; held gate/calibration and same-source paraphrase'))+'\n');print(canon(dict(intermediate_strict_correct=sum(x['strict_correct']for x in inventory),arms={k:v['all']for k,v in summ.items()},matched_residual=sum(x['matched']for x in match))))
if __name__=='__main__':main()
