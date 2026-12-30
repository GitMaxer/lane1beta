#!/usr/bin/env python3
"""Independent actual G15b source/context/code/owner/replay/physical receipt audit."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np,torch
from audit_g10b_native import tensor,score
from onset_source import source_cue,digest,require,sha,canon
from onset_context_amplitude import transform
from centered_apical_context import ContrastGate,actual_contrast,context_residual,represented_angle
from run_g15b_centered_native import SEED,ARMS,POLICIES,MODES,pack
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def reconstruct(r,score_ids,scores,stock,src):
 cc=r["contrast"];ids=cc["ids"];raw=tensor(cc["raw_codes"])if cc.get("raw_codes")is not None else torch.empty((0,64),dtype=torch.float32);require(len(raw)==len(ids),"actual retained native code inventory");mapping=dict(zip(ids,raw));require(len(mapping)==len(ids),"unique actual native active token IDs")
 class Fixture:
  _language_score_context=Flat._language_score_context
  def get_vec64(self,t):return mapping[t]
 f=Fixture();c=actual_contrast(f,score_ids,scores,src,stock);require(pack(c)==cc,"exact actual native token-code receipt reconstruction")
 if c["status"]=="qualified_centered_contrast":
  u=torch.stack([torch.nn.functional.normalize(v,dim=0)for v in raw]);require(torch.equal(u,c["codes"]),"native normalized token-code bytes");expected=(u.double().T@(c["weights"].double()-1./len(ids))).float();require(torch.equal(expected,c["delta"]),"independent exact centered actual code formula")
 return c


def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();by=collections.defaultdict(list);torch.set_num_threads(1)
 with a.raw.open('rb')as f:
  for line in f:h.update(line);r=json.loads(line);by[r['stage']].append(r)
 s=by['start'][0];t=by['terminal'][-1];trained=by['trained'][0];require(s['seed']==SEED and tuple(s['arms'])==ARMS and trained['tick']==1440 and t['train_ticks']==1440 and t['owner']==trained['owner']and t['W']==trained['W'],'same actual common owner terminal');require(all(len(by[k])==144 for k in ('relation_write','ca3_write','relation_trace','native_pair_credit')),'actual144 native lessons')
 cases={r['key']:r for r in s['cases']};require(len(cases)==24 and all(sha(r['prompt'].encode())==r['raw_sha']and r['response'].encode()not in r['prompt'].encode()for r in cases.values()),'actual literal source and hidden target absent')
 out=dict(raw_sha256=h.hexdigest(),status=t['status'],train_lessons=144,train_ticks=1440)
 if t['status']=='ABSTAIN_AUTHORITY':a.out.write_text(canon(out)+'\n');return
 acq=by['acquired_rows'][0];rows={r['row']:r for r in acq['rows']};require(len(rows)==12 and trained['actual_trace_status']==['unique']*12,'actual12 unique source rows');key_to_row={r['source_key']:r['row']for r in rows.values()};vocab=acq['active_tokens'];schema=collections.defaultdict(list)
 for w,z,trace,pair in zip(by['relation_write'],by['ca3_write'],by['relation_trace'],by['native_pair_credit']):
  k=w['source'];row=w['row'];require(k==z['key']==trace['source']and row==z['selected']==trace['row']and trace['status']=='unique'and cases[k]['split']=='train','native source/write/trace join');actual=sorted(pair['actual'],key=lambda x:x['target_position']);ids=[x['target_token_id']for x in actual];require(ids==rows[row]['trace']and ids[-1]==50256 and list(ids[:-1])==cases[k]['response_ids']and all(x['prefix_ids']==ids[:i]for i,x in enumerate(actual)),'actual live trace ids source join');schema[row].append(k)
 for row,r in rows.items():require(tensor(r['trace_tensor'])[:r['trace_len']].tolist()==r['trace']and len(schema[row])==12,'actual direct trace and exposure authority')
 W=tensor(acq['SWR_active']);full=acq['SWR_sha'];shield=acq['shield_sha'];doses=[];schedule=[(w['source'],w['row'])for w in by['relation_write']]
 for i,r in enumerate(by['replay_step'],1):
  k,row=schedule[i-1];require(r['step']==i and r['source']==k and r['row']==row and r['mode']=='typed'and r['target_from_live_trace']==rows[row]['trace'][0],'actual source-only common replay schedule');base=tensor(r['base'],64);cue=tensor(r['cue'],64);require(torch.equal(base,tensor(rows[row]['pole'],64))and torch.equal(cue,source_cue(cases[k]['prompt'].encode(),base,'typed')),'source cue exact');idx=torch.tensor(r['changed_indices']);before=tensor(r['before_rows']);after=tensor(r['after_rows']);require(torch.equal(W[idx],before)and digest(W)==r['W_active_before']and full==r['W_before']and shield==r['shield_before'],'actual sparse W before chain');W[idx]=after;require(digest(W)==r['W_active_after']and r['inactive_sha']==acq['SWR_inactive_sha']and r['base_W_sha']==acq['base_W_sha']and r['core_W_sha']==acq['core_W_sha'],'actual SWR-only after chain');real=float((after-before).norm());require(abs(real-r['actual_W_delta'])<=1e-8,'actual writer dose recomputed');doses.append(real);full=r['W_after'];shield=r['shield_after']
 out.update(replay_writes=len(doses),replay_dose_sum=sum(doses))
 if t['status']!='COMPLETE':a.out.write_text(canon(out)+'\n');return
 replay=by['common_replay_terminal'][0];require(len(doses)==144 and all(abs(x-.01)<2e-6 for x in doses)and replay['SWR_sha']==full and replay['W']==trained['W'],'actual common replay equal dose')
 inventory={}
 for r in by['score_inventory']:
  row=r['row'];k=r['key'];require(r['target_input']is False and r['gate']==12. and k==rows[row]['source_key']and r['score_ids']==vocab,'actual gate source inventory');scores=tensor(r['scores']);ctx=tensor(r['context'],64);src=tensor(r['cue'],64);c=reconstruct(r,vocab,scores,ctx,src);inventory[k]=dict(source=r['source'],key=k,group=r['group'],query=r['query'],pair=r['pair'],partition=r['partition'],scores=scores,context=ctx,contrast=c)
 fit=[r for r in inventory.values()if r['partition']=='fit'];cal=[r for r in inventory.values()if r['partition']=='cal'];g=ContrastGate(fit,cal);require(all(by['confidence_frozen'][0][k]==v for k,v in g.summary.items()),'frozen confidence exactly FIT/CAL no held')
 donors=by['donor_map'][0]['rows'];require(set(donors)==set(inventory)and all(inventory[k]['pair']==inventory[v]['pair']and inventory[k]['group']!=inventory[v]['group']and inventory[k]['partition']==inventory[v]['partition']and inventory[k]['query']==inventory[v]['query'] for k,v in donors.items()),'deranged source-only donor within query partition')
 panels=collections.defaultdict(dict);score_count=0;eval_ticks=0
 for r in by['panel']:
  arm=r['arm'];k=r['key'];c=cases[k];row=key_to_row[c['source_key']];expected_owner=trained['owner']if arm=='no_replay_typed'else replay['owner'];require(r['owner_after']==expected_owner and r['W_after']==trained['W']and r['sidecar_after']==trained['sidecar']and r['expected']==rows[row]['trace']and k not in panels[arm],'exact common arm source and owner');a0=r['actual'];require(bool(r['exact'])==bool(a0['decision_ids']==r['expected']and a0['learned_eos']and a0['eventless_decisions']==0 and a0['observed_output'].strip()==c['response']),'native full free exact metric')
  phys=[e for e in r['events']if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(trained['tick']+1,trained['tick']+1+a0['physical_ticks'])),'native physical ticks');eval_ticks+=len(phys);scores=[score(q)for q in r['ranks']];score_count+=len(scores)
  base=arm in ('no_replay_typed','stock_normalized');tag='g14'if base else'g15b';q=[v for v in r['transport']if v['stage']==tag+'_context_return'];native=[v for v in r['transport']if v['stage']==tag+'_actual_native_onset'];fused=[v for v in r['transport']if v['stage']==tag+'_fused_transport'];require(len(q)==len(native)==len(fused),'actual transport chain complete');require(all(not v['modified']for v in r['transport']if v['stage']==tag+'_continuation_native')and all(not v['modified']for v in r['onset']if v['stage']=='native_continuation_cue'),'continuation untouched')
  rec=dict(source=k,split=c['split'],partition=c['partition'],group=c['group'],exact=r['exact'],first_correct=bool(r['ranks']and r['ranks'][0]['eventful']and r['ranks'][0]['winner']==r['expected'][0]),immediate_eos=a0['immediate_eos'],learned_eos=a0['learned_eos'],eventful=bool(r['ranks']and r['ranks'][0]['eventful']),score_sha=scores[0]if scores else None,score_shas=scores,decision_ids=a0['decision_ids'],ticks=a0['physical_ticks'],transport_complete=bool(q))
  if q:
   require(len(q)==1,'one actual onset transport');q,native,fused=q[0],native[0],fused[0];stock=tensor(q['stock_context'],64);src=tensor(q['source_cue'],64);actual=tensor(q['returned_context'],64);ap=tensor(q['actual_scores']);require(torch.equal(src,source_cue(c['prompt'].encode(),tensor(rows[row]['pole'],64),'typed')),'actual source cue exact')
   if arm!='no_replay_typed':require(torch.equal(ap,inventory[c['source_key']]['scores'])and torch.equal(stock,inventory[c['source_key']]['context']),'actual intermediate scores fixed across arm')
   if base:expected,info=transform(src,stock,ap,None,'stock_normalized');alpha=info['alpha']
   else:
    policy,mode=('small_cal','fallback')if arm=='fallback'else next((p,arm[len(p)+1:])for p in POLICIES if arm.startswith(p+'_'));contrast=reconstruct(q,vocab,ap,stock,src);require(pack(contrast)==pack(inventory[c['source_key']]['contrast']),'actual intermediate code and contrast fixed across arm');donor=None
    if mode=='centered_deranged':donor=inventory[donors[c['source_key']]]['contrast'];require(torch.equal(tensor(q['donor_delta'],64),donor['delta']),'exact actual source-deranged centered contrast')
    expected,info=context_residual(src,contrast,g,policy,mode,donor);alpha=info['nominal']
   require(torch.equal(expected,actual)and info['status']==q['status'],'independent exact native seam transform');fx=tensor(fused['actual_fused_input'],64);fy=tensor(fused['actual_transmitted'],64);require(native['returned_context_sha']==digest(actual)and native['fused']['input_sha']==digest(fx)and native['fused']['output_sha']==digest(fy)and native['row']==row,'actual fused context consumed');res=native['actual_resonance'];require(abs(native['actual_ca3_norm']-(float(actual.norm())if float(actual.norm())>0 else 1.)*res)<3e-6,'actual CA3 amplitude including zero fallback');dc=[e for e in r['events']if e['stage']=='decoder_component'and e['pos']==0];require(dc and dc[0]['presented']['sha256']==native['presented']['sha256'],'actual native physical component presentation join');tensor(dc[0]['presented']);tensor(dc[0]['read']);rec.update(status=q['status'],angle=q['angle'],alpha=alpha,context_norm=float(actual.norm()),actual_ca3_norm=native['actual_ca3_norm'],source_cue_sha=digest(src),returned_context_sha=digest(actual),fused_sha=digest(fx),read_sha=dc[0]['read']['sha256'])
  panels[arm][k]=rec
 require(set(panels)==set(ARMS)and all(len(z)==24 for z in panels.values()),'full common owner read arms');matched={}
 for policy in POLICIES:
  count=0
  for k in cases:
   z=[panels[policy+'_'+m][k]for m in MODES]
   if all(x.get('status')=='source_preserving_'+m for x,m in zip(z,MODES)):
    require(max(x['angle']for x in z)-min(x['angle']for x in z)<2e-6 and max(x['context_norm']for x in z)-min(x['context_norm']for x in z)<2e-6 and len({x['source_cue_sha']for x in z})==1,'exact matched source/angle/norm residual controls');count+=1
  matched[policy]=count
 summary={};base=panels['no_replay_typed'];fallback=panels['fallback']
 for arm,z in panels.items():
  summary[arm]={}
  for part in ('fit','cal','held','all'):
   rr=[x for x in z.values()if part=='all'or x['partition']==part];summary[arm][part]=dict(n=len(rr),exact=sum(x['exact']for x in rr),first_correct=sum(x['first_correct']for x in rr),immediate_eos=sum(x['immediate_eos']for x in rr),learned_eos=sum(x['learned_eos']for x in rr),old_exact_retained=sum(base[x['source']]['exact']and x['exact']for x in rr),old_exact_losses=sum(base[x['source']]['exact']and not x['exact']for x in rr),new_exact=sum(not base[x['source']]['exact']and x['exact']for x in rr),gain_vs_fallback=sum(not fallback[x['source']]['exact']and x['exact']for x in rr),loss_vs_fallback=sum(fallback[x['source']]['exact']and not x['exact']for x in rr),transport_complete=sum(x['transport_complete']for x in rr))
 rawpanels={(r['arm'],r['key']):r for r in by['panel']};parity={}
 for k in cases:
  a0=rawpanels[('no_replay_typed',k)];b0=rawpanels[('fallback',k)];physical=lambda r:[{i:v for i,v in e.items()if i!='caller'}for e in r['events']if e['stage'] in ('physical','decoder_component')];parity[k]=dict(decision=base[k]['decision_ids']==fallback[k]['decision_ids'],full_scores=base[k]['score_shas']==fallback[k]['score_shas'],physical=physical(a0)==physical(b0))
 gates={}
 for policy in POLICIES:
  own=summary[policy+'_centered'];controls=[summary[policy+'_'+m]for m in ('positive','centered_deranged','centered_orthogonal')];strong=own['held']['exact']>max(c['held']['exact']for c in controls);old=own['all']['old_exact_losses']==own['all']['loss_vs_fallback']==0;held_gain=own['held']['gain_vs_fallback']>0;all_matched=matched[policy]==24;gates[policy]=dict(held_strict_over_all_controls=strong,no_previous_correct_loss=old,held_gain_vs_fallback=held_gain,all_sources_matched=all_matched,qualified_for_independent_repeat=strong and old and held_gain and all_matched)
 out.update(native_eval_ticks=eval_ticks,full_score_arrays=score_count,arms=summary,matched_complete_sources=matched,baseline_fallback_exact=parity,prospective_gate=gates,panels=dict(panels),claim_boundary='same acquired owner and replay W, conditional source context transport only; held gate/calibration and paraphrase, not new knowledge');a.out.write_text(canon(out)+'\n');print(canon(dict(arms=summary,matched_complete_sources=matched)))
if __name__=='__main__':main()
