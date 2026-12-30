#!/usr/bin/env python3
"""Independent raw V17b pilot check; no owner and no native efficacy."""
import argparse,base64,gzip,hashlib,json,math,collections
from pathlib import Path
import numpy as np
import torch

def sha(b):return hashlib.sha256(b).hexdigest()
def need(x,m):
    if not x:raise RuntimeError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def audit(path):
    torch.set_num_threads(1);raw=gzip.decompress(path.read_bytes());rows=[json.loads(l)for l in raw.splitlines()];stages=collections.Counter(r['stage']for r in rows);need(rows[-1]['status']=='SAFE_MECHANISM_PILOT_COMPLETE' and rows[-1]['exact_original_restore'] and not any(rows[-1][k]for k in ('A_acquired','active_phase','active_factorial','release_permitted')),'explicit safe terminal')
    by=lambda s:[r for r in rows if r['stage']==s]
    start=by('v17b_start')[0];need(start['seed']==3719 and start['mode']=='pristine-pilot' and not start['raw_strict_parity_waived'],'same fixed pilot and raw gate')
    verified=0
    def tensor(z,shape):
        nonlocal verified
        b=base64.b64decode(z['b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy();need(sha(b)==z['raw_sha'] and z['shape']==shape and a.size==math.prod(shape) and np.isfinite(a).all(),'actual FP32 payload checked');verified+=1;return a
    wr=by('v17_native_prewrite');dry=by('v17b_detached_prewrite');physical=by('v17_token_physical');cue={r['lesson']:r for r in by('v17_source_selected')};body={r['lesson']:r for r in by('v17_native_source_writer')};need(len(wr)==len(dry)==len(physical)==4 and len(cue)==len(body)==2,'complete actual 4 position two-source native records')
    got=[];last=start['owner']['W']
    for w,d,p in zip(wr,dry,physical):
        need(w['lesson']==d['lesson']==p['lesson'] and w['position']==d['position']==p['position'] and w['source_instance_sha']==p['source_instance_sha']==d['source_instance_sha'] and p['eventful'] and w['scored'] and d['eventful'],'exact actual ordinary teacher/source/physical position')
        need(w['ticks']==p['ticks'] and w['physical_teacher_receipt']==p['physical_sha'] and w['source_cue_receipt']==p['cue_sha']==cue[w['lesson']]['cue_sha']==body[w['lesson']]['cue_sha'],'actual source cue physical writer join')
        need(w['W_before']==d['W_before']==last and w['W_after']==d['actual_stock_W_after']==w['rounded_certificate']['expected_after'] and d['stock_prediction']==w['rounded_certificate'],'native chronological represented W certificate');last=w['W_after']
        read=tensor(w['read'],[516]);wrread=tensor(w['actual_writer_read'],[516]);scores=tensor(w['scores'],[50257]);err=tensor(w['ordinary_error'],[50257]);wrerr=tensor(w['actual_writer_error'],[50257]);e=-torch.softmax(torch.from_numpy(scores),0);e[int(w['teacher_target'])]+=1
        need(np.array_equal(read,wrread) and np.array_equal(e.numpy(),err) and np.array_equal(err,wrerr),'actual original ordinary full-vocab native teacher error/read exact')
        vm=d['virtual_v18'];need(d['actual_stock_receipt_sha']==w['receipt_sha'] and d['actual_stock_applied']==w['actual_applied'] and d['actual_stock_error_unchanged'] and not d['proposal_applied'] and not d['active_phase'] and w['v18_match'] is None and vm['qualified'] and vm['actual']<=vm['target']<w['actual_applied'],'V18 virtual proposal not applied, ordinary W received')
        got.append(dict(lesson=w['lesson'],position=w['position'],phase=w['phase'],ticks=w['ticks'],stock=w['actual_applied'],virtual_target=vm['target'],virtual_applied_counterfactual_only=vm['actual'],virtual_underfill=vm['underfill'],actual_writer_error_sha=w['actual_writer_error']['raw_sha']))
    panels=by('v17_actual_free');need(len(panels)==4 and len({r['source_instance_sha']for r in panels})==4,'exact unique free source checks');pp=[]
    for p in panels:
        need(p['literal_source_scope_authority'] and not p['target_output_authority'] and not p['teacher_forced'] and p['owner']['W']==last and len(p['ranks'])==1,'actual restored probe on post ordinary W')
        native=p['ranks'][0];b=base64.b64decode(native['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4');need(native['eventful'] and s.size==50257 and np.isfinite(s).all() and sha(b)==native['score_f32_sha256'] and int(s.argmax())==native['winner'],'actual independent full-vocab winner');verified+=1
        z=[r for r in p['source_receipts']if r['stage']=='v17_source_selected'];need(len(z)==1 and z[0]['foreign_fallback'] is False and not z[0]['output_authority'],'no foreign row or output authority');q=z[0];ap=[r for r in p['source_receipts']if r['stage']=='v17_actual_apical_context'];need(len(ap)==1,'native apical source scope')
        if p['tag']=='safe-known-native-rows':need(p['learned_row_authority'] and q['selected_row'] is not None and not q['rowless_known_geometry'] and ap[0]['row']==q['selected_row'],'actual own selected row')
        else:need(p['tag']=='safe-known-composition-rowless' and not p['learned_row_authority'] and q['selected_row'] is None and q['rowless_known_geometry'] and ap[0]['row'] is None,'known composition rowless and no foreign cue')
        pp.append(dict(source=p['source_instance_sha'],tag=p['tag'],row=q['selected_row'],eventful=True,physical_ticks=p['actual']['physical_ticks'],decision_ids=p['actual']['decision_ids'],exact=p['exact'],learned_eos=p['actual']['learned_eos'],apical=ap[0]['reason']))
    u=by('v17b_unknown_refusal');need(len(u)==4 and len({r['source_instance_sha']for r in u})==4 and all(r['before']==r['after'] and not r['foreign_cue'] and not r['output_authority'] and not r['source_authority'] and r['reason']=='unknown_reference_before_any_native_experiment' for r in u),'unknown source admission preflight only exact state')
    return dict(raw_sha=sha(raw),gzip_sha=sha(path.read_bytes()),raw_bytes=len(raw),stages=dict(stages),verified_FP32_arrays=verified,ordinary_teacher_positions=got,source_writers=len(body),free_panels=pp,free_physical_ticks=sum(r['physical_ticks']for r in pp),train_physical_ticks=by('training')[0]['physical_ticks'],unknown_source_admission_preflight_exact=len(u),unknown_end_to_end_native_claim=False,actual_phase_writer=False,active_factorial=False,acquired=False,terminal=rows[-1])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();q=audit(a.raw);a.out.write_text(json.dumps(q,sort_keys=True,indent=2)+'\n');print(json.dumps(q,sort_keys=True))
