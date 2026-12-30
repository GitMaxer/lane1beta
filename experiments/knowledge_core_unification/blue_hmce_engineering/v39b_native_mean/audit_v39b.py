#!/usr/bin/env python3
"""Independent exact recorded score verification, ledger/phase guard summary; no scoring reconstruction."""
import argparse,base64,gzip,hashlib,json,struct
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

def require(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def native_hash(b,n):
    raw=str(('torch.float32',(n,))).encode('ascii')+b'\0'+hashlib.sha256(b).digest();return sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(raw))+raw)
def first_read_sha(z):
    r=z['ranks'][0]
    if not r['eventful']:return None
    matches=[]
    for e in z['events']:
        if e['stage']=='decoder_component' and e['pos']==0:
            x=e['read'];b=base64.b64decode(x['b64'],validate=True);require(len(b)==516*4 and sha(b)==x.get('sha256',x.get('raw_sha')),'exact actual read bytes')
            if native_hash(b,516)==r['feature_sha256']:matches.append(sha(b))
    require(matches,'exact committed first decoder read hash');return matches[-1]
def audit(path,partial=False):
    h=hashlib.sha256();counts=Counter();panels=defaultdict(dict);gates=[];arms=[];term=None;start=None;score_count=0;train=[];identity=[];checkpoints=[];factorial=[];a_arms=[]
    with gzip.open(path,'rb')as f:
        for l in f:
            h.update(l);z=json.loads(l);st=z['stage'];counts[st]+=1
            if st=='v39b_start':start={k:v for k,v in z.items()if k!='owner'}
            if st=='terminal':term=z
            if st=='v39b_A_gate':gates.append(z)
            if st=='v39b_arm':arms.append(z)
            if st=='v39b_A_arm':a_arms.append(z)
            if st=='v39b_checkpoint':checkpoints.append(z)
            if st=='v39b_endpoint_factorial':factorial.append(z)
            if st=='v39b_frozen_transport':identity.append(z)
            if st=='v17d_A_wave_terminal':train.append({k:z[k]for k in ('wave','training','source_native_writes')})
            if st not in ('v17_actual_free','v39b_actual_free'):continue
            for r in z['ranks']:
                b=base64.b64decode(r['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4');require(s.shape==(50257,)and np.isfinite(s).all()and sha(b)==r['score_f32_sha256'],'exact full actual score bytes');score_count+=1
                if r['eventful']:require(int(s.argmax())==r['winner'] and r['target'] is None,'actual target-free argmax')
            q=[r for r in z['source_receipts'] if r['stage']=='v17_source_selected'];require(len(q)==1,'one actual selected source');q=q[0]
            trans=z.get('transport',[]);require(all(x['position']==0 and x['prefix']==[] and x['eventful'] and x['row']==q['selected_row'] and x['qsha']==q['actual_postcleanup_sha'] for x in trans),'actual phase0 source-bound transport receipt')
            row=dict(source=z['source_id'],category=z['category'],exact=z['exact'],expected=z['expected'],actual={k:z['actual'][k] for k in ('decision_ids','learned_eos','eventless_decisions','observed_output','physical_ticks')},first_eventful=z['ranks'][0]['eventful'],first_winner=z['ranks'][0]['winner'],first_read_sha=first_read_sha(z),score_hashes=[r['score_f32_sha256'] for r in z['ranks']],q_sha=q['actual_postcleanup_sha'],row=q['selected_row'],transport=trans,physical=[(r['tick'],r['input']['sha256'],r['spikes']['sha256'],r['mesh']['sha256'])for r in z['events']if r['stage']=='physical'])
            k=z['source_instance_sha'];require(k not in panels[z['tag']],'unique actual free observation');panels[z['tag']][k]=row
    require(start is not None and (partial or term is not None and term.get('original_restore')),'actual terminal and exact restoration required')
    if term is None:require(partial,'partial explicitly requested');term={'status':'PARTIAL_NO_TERMINAL','original_restore':False}
    result=dict(start=start,terminal=term,gates=gates,counts=dict(counts),score_arrays=score_count,raw_decompressed_sha256=h.hexdigest(),raw_compressed_sha256=sha(path.read_bytes()),training=train,transport_models=identity,arm_summaries=arms,A_arm_summaries=a_arms,checkpoints=checkpoints,factorial=factorial,panel_counts={k:len(v)for k,v in panels.items()},panels=panels)
    result['panel_exact']={k:sum(z['exact'] for z in v.values()) for k,v in panels.items()}
    result['panel_first_correct']={k:sum(z['first_eventful'] and z['first_winner']==z['expected'][0] for z in v.values()) for k,v in panels.items()}
    result['panel_natural_eos']={k:sum(z['actual']['learned_eos'] for z in v.values()) for k,v in panels.items()}
    if 'A-after-B' in panels and len(panels['A-after-B'])==24:
        before=panels['A288'] if 'A288' in panels else panels['A192'];after=panels['A-after-B'];prior=panels['A-pristine'];known={k for k in before if before[k]['exact'] and not prior[k]['exact']};result['A_stock_genuine_retention']={'prior_distinct_addresses':len({(before[k]['row'],before[k]['q_sha']) for k in known}),'prior':len(known),'retained':sum(after[k]['exact'] for k in known),'same_q':sum(before[k]['q_sha']==after[k]['q_sha'] for k in before),'same_row':sum(before[k]['row']==after[k]['row'] for k in before),'same_row_q':sum(before[k]['row']==after[k]['row'] and before[k]['q_sha']==after[k]['q_sha'] for k in before),'first_eventful_after':sum(z['first_eventful'] for z in after.values())}
    if factorial:
        require(len(factorial)==1 and len(factorial[0]['rows'])==24,'complete exact endpoint factorial')
        rows=factorial[0]['rows'];good=[z for z in rows if z['prior_exact']]
        result['endpoint_first_token']={n:{'prior_exact_n':len(good),'correct':sum(z['metrics'][n]['winner']==z['target']for z in good),'target_minus_eos_median':float(np.median([z['metrics'][n]['target_minus_eos']for z in good])) if good else None}for n in ('AA','BB','AB','BA','mean_BB')}
    if 'A-after-B' in panels and len(panels['A-after-B'])==24:
        prior=panels['A-pristine'];old=panels['A192'] if 'A288' not in panels else panels['A288'];stock=panels['A-after-B'];A=set(old);genuine={k for k in A if old[k]['exact'] and not prior[k]['exact']};retained={k for k in genuine if stock[k]['exact']}
        comparison={}
        for tag in ('ledger_mean','ledger_block_sham'):
            arm=panels.get(tag,{})
            if not A.issubset(arm):continue
            now={k for k in genuine if arm[k]['exact']};comparison[tag]=dict(genuine_prior=len(genuine),stock_retained=len(retained),retained=len(now),recovered=len(now-retained),lost_stock=len(retained-now),first_correct=sum(arm[k]['first_eventful'] and arm[k]['first_winner']==arm[k]['expected'][0] for k in genuine),natural_eos=sum(arm[k]['actual']['learned_eos']for k in genuine),transport=sum(bool(arm[k]['transport'])for k in A))
        result['complete_A_comparisons']=comparison
        if all(A.issubset(panels.get(tag,{})) for tag in ('ledger_mean','ledger_block_sham')):
            n=0;paired_dose=[];before_equal=0;physical_before_equal=0
            for k in A:
                x=stock[k];m=panels['ledger_mean'][k];s=panels['ledger_block_sham'][k]
                if not m['transport'] and not s['transport']:continue
                mm=[r for r in m['transport']if r['after_sha']==m['first_read_sha']];ss=[r for r in s['transport']if r['after_sha']==s['first_read_sha']];require(mm and ss,'native committed transformed read joined to actual transport')
                mt,st=mm[-1],ss[-1];require(mt['before_sha']==st['before_sha']==x['first_read_sha'],'exact stock first read before both interventions');require(mt['qsha']==st['qsha']==x['q_sha'] and mt['row']==st['row']==x['row'],'exact same old native address');require(np.allclose(mt['block_norms'],st['block_norms'],atol=1e-12,rtol=0),'actual per-block norm-matched sham');n+=1;before_equal+=1;paired_dose.append(max(abs(a-b)for a,b in zip(mt['block_norms'],st['block_norms'])))
            result['independent_native_transport_join']=dict(actual_committed_pairs=n,exact_stock_read_before_pairs=before_equal,max_block_norm_difference=max(paired_dose,default=0.))
    if term['status']=='ACTUAL_V39B_READ_ONLY_COMPLETE':
        prior=panels['A-pristine'];old=panels['A192'] if 'A288' not in panels else panels['A288'];stock={**panels['A-after-B'],**panels['B-after']};A=set(old);B=set(panels['B-after']);genuine={k for k in A if old[k]['exact'] and not prior[k]['exact']};retained={k for k in genuine if stock[k]['exact']};require(len(A)==24 and len(B)==48,'complete stock A/B roster')
        scores={}
        for tag in ('ledger_mean','ledger_block_sham'):
            arm=panels[tag];require(set(arm)==A|B,'complete and identical arms');new={k for k in genuine if arm[k]['exact']};parity=sum(all(arm[k][f]==stock[k][f] for f in ('score_hashes','physical','actual'))for k in B);scope=sum(bool(arm[k]['transport'])for k in B)
            scores[tag]=dict(genuine_prior=len(genuine),stock_retained=len(retained),retained=len(new),recovered=len(new-retained),lost_stock=len(retained-new),B_exact=sum(arm[k]['exact']for k in B),B_parity=parity,B_scope=scope)
        result['independent_comparisons']=scores
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--partial',action='store_true');a=p.parse_args();d=audit(a.raw,a.partial);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in d.items()if k not in ('panels','training','transport_models','factorial','checkpoints')},sort_keys=True))
