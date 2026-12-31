"""Read-only causal accounting of real native teacher/free receipts."""
import argparse,json,collections
from pathlib import Path
from hashlib import sha256
import numpy as np
from .wave21_native import WORDS


def load(trace,partial=False):
    groups=[];free=[];expected=[];idx=0;stage='';ids=None
    lines=trace.read_text().splitlines()
    for i,line in enumerate(lines):
        try:r=json.loads(line)
        except json.JSONDecodeError:
            if partial and i==len(lines)-1:break
            raise
        kind=r['kind']
        if kind=='stage':stage=r['name']
        elif kind=='train_begin':
            ids=r['probe_tokens'];expected=[(tuple(p['stimulus']),p['response'][0],phase)for p in r['pairs']for phase in (True,False)];idx=0
        elif kind=='teacher':
            q,t,o=expected[idx];idx+=1
            if r['onset']!=o or r['target']!=(t if o else ids[-1]):raise ValueError('teacher alignment')
            groups.append(dict(r,stimulus=q,content=t))
        elif kind=='train_end':
            if idx!=len(expected):raise ValueError('full teacher receipt pairing')
        elif kind=='free':free.append(dict(r,stage=stage))
    return groups,free,ids

def audit(native,trace):
    T,F,ids=load(trace,partial=native['status']!='complete');assert ids and len(ids)==6;word=dict(zip(WORDS,ids[:-1]));names=dict(zip(ids,(*WORDS,'EOS')));cols={t:i for i,t in enumerate(ids)}
    rows={r['prompt']:r for r in native['cases']};gate=[r for r in F if r['stage']=='gate'and r['pos']==0];assert len(gate)==19
    first=np.asarray(T[0]['w_before']);final=np.asarray(T[-1]['w_after']);last=[r for r in T if r['wave']==3 and r['onset'] and r['eventful']]
    classes=sorted({r['content']for r in last});proto=np.stack([np.asarray([r['read']for r in last if r['content']==t]).mean(axis=0)for t in classes]);readshape=proto.shape[1]
    dose=collections.defaultdict(lambda:dict(onset_count=0,stop_count=0,onset_eventful=0,stop_eventful=0,own_onset_update_norm=0.,cross_onset_update_norm=0.,stop_update_norm=0.))
    deltas=[]
    for r in T:
        t=r['content'];d=np.asarray(r['w_after'])-np.asarray(r['w_before']);cur=dose[names[t]];phase='onset'if r['onset']else 'stop';cur[phase+'_count']+=1;cur[phase+'_eventful']+=int(r['eventful'])
        if r['onset']:
            cur['own_onset_update_norm']+=float(np.linalg.norm(d[cols[t]]));cur['cross_onset_update_norm']+=float(np.linalg.norm(np.delete(d,cols[t],axis=0)))
        else:cur['stop_update_norm']+=float(np.linalg.norm(d))
        deltas.append((names[t],phase,d))
    results=[]
    for r in gate:
        case=rows[r['prompt']];t=word[case['answer']];target=cols[t];competitors=[word[x]for x in WORDS[:3] if word[x]!=t];rival=max(competitors,key=lambda k:r['score']['probe'][str(k)]['score']);rv=cols[rival];v=np.asarray(r['read']);actual=np.asarray(r['w']);
        # Full-vocab winner/rank observed directly. Fixed old rival accounting
        # does not assume other unprobed columns are unchanged.
        start=float((first[target]-first[rv])@v);end=float((final[target]-final[rv])@v);observed=float(r['score']['probe'][str(t)]['score']-r['score']['probe'][str(rival)]['score']);a=collections.defaultdict(float)
        for lab,phase,d in deltas:a[lab+':'+phase]+=float((d[target]-d[rv])@v)
        closure=abs((start+sum(a.values()))-end);actual_final=float(np.max(abs(actual-final)));near=classes[int(np.argmin(np.sum((proto-v[None,:])**2,axis=1)))]
        results.append(dict(prompt=r['prompt'],split=case['split'],target=case['answer'],native_winner=int(r['score']['winner']),target_rank=r['score']['probe'][str(t)]['rank'],eventful=r['eventful'],rival=names[rival],margin_initial=start,margin_final=end,margin_observed=observed,contributions=dict(a),accounting_closure=closure,final_W_max_error=actual_final,nearest_teacher_read=names[near],teacher_read_correct=bool(near==t),read_sha=sha256(np.asarray(v,'<f4').tobytes()).hexdigest(),mesh_layers={k:{i:v for i,v in z.items()if i!='vector'}for k,z in r['physical'].items()}))
    cal=[x for x in results if x['split']=='cal_train'];old=[x for x in results if x['split']=='old_train']
    return dict(seed=native['seed'],status=native['status'],class_exposure_balanced=native['class_exposure_balanced'],gate=native['gate']['qualified'],actual_ticks=native.get('total_actual_ticks',native['train_ticks']+native['pre']['physical_ticks']+native['gate']['post']['physical_ticks']),probe_ids=ids,read_dim=readshape,teacher_events=len(T),dose=dict(dose),max_score_closure=max(r['closure']for r in T+F),max_accounting_closure=max(r['accounting_closure']for r in results),max_final_W_error=max(r['final_W_max_error']for r in results),cal_prototype_correct=sum(x['teacher_read_correct']for x in cal),old_prototype_correct=sum(x['teacher_read_correct']for x in old),rows=results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();q=audit(json.loads(a.native.read_text()),a.trace);a.out.write_text(json.dumps(q,indent=2,allow_nan=False)+'\n');print({k:v for k,v in q.items()if k!='rows'})
