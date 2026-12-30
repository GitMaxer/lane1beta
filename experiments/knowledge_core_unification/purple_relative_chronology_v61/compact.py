"""Public compact verification ledger for P61 (no full 50k score arrays).

Full raw is retained with exact SHA and audited independently; compact ledger
can reconstruct pathway/physical/read comparisons and phase input codes, but
not verify argmax from absent scores or recompute score-distance values.
"""
import argparse,gzip,json,collections
from pathlib import Path
import numpy as np,torch
from audit import read_rows,prep_frames,axis_frame,typed,don,require,physical_pair,array_distance
from relative_path import Frame,descriptors
def build(path,qualified_path,out):
    digest,rows=read_rows(path);official=json.loads(qualified_path.read_text())['native'];require(digest==official['raw_sha']and official['actual_panels']==84,'exact independent completed native audit first')
    ct=next(x for x in rows if x['stage']=='common_observed_owner');panels=[]
    for p in rows:
        if p['stage']!='panel':continue
        f,d=axis_frame(p,ct);ft=don.feature_panel(p)
        rd=None
        if ft['event']:
            hits=[x['read']for x in p['events']if x['stage']=='decoder_component'and x['pos']==0 and x['prefix']==[] and don.typed_sha(x['read'])==p['ranks'][0]['feature_sha256']]
            require(hits and hits[-1]['sha256']==ft['read_sha'],'actual first read join');rd=hits[-1]
        scores=[dict(position=r['position'],prefix=r['prefix'],eventful=r['eventful'],score_sha=r['score_f32_sha256'],feature_sha=r['feature_sha256'],full_vocabulary_count=r['full_vocabulary_count'],raw_argmax=rec['argmax'])for r,rec in zip(p['ranks'],p['receipts'])]
        panels.append(dict(key=p['key'],group=p['group'],split=p['split'],arm=p['arm'],phase=p['phase'],source_sha=p['source_sha'],owner_after=p['owner_after'],W_after=p['W_after'],ledger_after=p['ledger_after'],path=d,frames=[vars(q)for q in f],events=prep_frames(p),first_read=rd,actual_decisions=p['actual']['decision_ids'],learned_eos=p['actual']['learned_eos'],physical_ticks=p['actual']['physical_ticks'],scores=scores,proof=p['proof'],parity_sha=p['parity_sha']))
    require(len(panels)==84,'complete native ledger')
    compact=dict(raw_sha=digest,owner=ct['owner'],W=ct['W'],ledger=ct['ledger'],observed_boundary_tick=ct['tick'],panels=panels,scope='actual compact physical/input/read vectors and fullscore hash/verified native decision metadata; full raw audit separate')
    out.write_bytes(gzip.compress(json.dumps(compact,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0))
def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))
def replay(path,audit_path):
    z=load(path);a=json.loads(audit_path.read_text())['native'];require(z['raw_sha']==a['raw_sha']and len(z['panels'])==84,'exact complete native compact identity')
    seen={}
    for p in z['panels']:
        key=(p['group'],p['arm'],p['phase']);require(key not in seen,'unique compact native panel')
        require(p['owner_after']==z['owner']and p['W_after']==z['W']and p['ledger_after']==z['ledger']and p['proof']['qualified'],'recorded native owner/authority receipts')
        f=tuple(Frame(**q)for q in p['frames']);re=descriptors(f,z['observed_boundary_tick'],source_sha=p['source_sha'],authority=True)
        require(re==p['path'],'reconstructed exact source/relative path')
        require(len(f)==len(p['events'])and all(x.tick==y['tick']and x.input_sha==y['input']['sha256']for x,y in zip(f,p['events'])),'actual typed input/tick join')
        for q in p['events']:
            for k in ('input','router','spikes','mesh','weights','final','winner'):typed(q[k])
        scores=p['scores'];require(1<=len(scores)<=2 and all(r['full_vocabulary_count']==50257 for r in scores),'fullscore size receipt metadata')
        if p['first_read'] is not None:
            require(scores[0]['eventful']and don.typed_sha(p['first_read'])==scores[0]['feature_sha'],'actual first read typed SHA');typed(p['first_read'])
        else:require(not scores[0]['eventful'],'unavailable first read')
        require(p['actual_decisions']==[r['raw_argmax']for r in scores if r['eventful']],'actual decision metadata joins verified observed argmax receipts')
        seen[key]=p
    checks=0
    for name,pairs in a['pairs'].items():
        for r in pairs:
            g=r['group'];x=seen[g,r['left'],'before'if name=='baseline_repeat'else'extension'];y=seen[g,r['right'],'after'if name=='baseline_repeat'else'extension']
            require(r['physical']==physical_pair(x,y),'reproduced actual prep-frame contrast')
            d,e=x['path'],y['path'];require(r['same_relative_event']==(d['relative_event_sha']==e['relative_event_sha'])and r['same_relative_clock']==(d['relative_clock_sha']==e['relative_clock_sha'])and r['same_bag']==(d['bag_sha']==e['bag_sha']),'reproduced relative path comparisons')
            if r['both_first_eventful']:
                require(r['first_read_equal']==(x['first_read']['sha256']==y['first_read']['sha256']) and abs(r['read_distance']-array_distance(typed(x['first_read']),typed(y['first_read'])))<1e-14,'reproduced actual first read equality and distance')
                require(r['full_score_equal']==(x['scores'][0]['score_sha']==y['scores'][0]['score_sha'])and r['first_winner_equal']==(x['scores'][0]['raw_argmax']==y['scores'][0]['raw_argmax']),'verified reported fullscore-hash/winner metadata, not full raw score bytes')
            checks+=1
    return dict(panels=len(seen),paired_contrast_checks=checks,raw_sha=z['raw_sha'],scope='reproduced compact actual relative path/typed physical/read comparisons and verified score hash/winner receipt metadata; uncompressed fullscore arrays not present')
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path);p.add_argument('--qualified',type=Path,required=True);p.add_argument('--compact',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.native:build(a.native,a.qualified,a.compact)
 out=replay(a.compact,a.qualified);a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
