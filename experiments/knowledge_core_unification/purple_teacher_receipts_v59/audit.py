"""Independent native teacher receipt replay and P19 parity auditor."""
import argparse,base64,gzip,hashlib,json,math,sys
from pathlib import Path
import torch
from capture import sha,req,V,EOS,native_margins
def decode(r):
    b=base64.b64decode(r['b64'],validate=True)
    req(r['dtype']=='float32'and len(b)%4==0 and hashlib.sha256(b).hexdigest()==r['sha256'],'exact archived tensor bytes')
    x=torch.frombuffer(bytearray(b),dtype=torch.float32)
    req(list(x.shape)==r['shape'] and bool(torch.isfinite(x).all()),'actual tensor shape/finite')
    return x
def panels(run):
    p={}
    for tag,group in run['panels'].items():
        for q in group:
            key=tag+'/'+q['key'];req(key not in p,'unique free source/tag')
            p[key]=dict(owner=q['owner'],exact=q['exact'],clock=q['clock'],actual={k:q['actual'].get(k) for k in ('decision_ids','learned_eos','eventless_decisions','observed_output')},ranks=[{k:z.get(k) for k in ('position','eventful','winner','score_f32_sha256')}for z in q['ranks']])
    return p
def teacher_rows(path):
    rr=[]
    for l in path.read_text().splitlines():
        w=json.loads(l)
        rr += [z['receipt'] for z in w['records']if z['stage']=='writer']
    return rr
def source_rows(path):
    out={}
    for l in path.read_text().splitlines():
        w=json.loads(l)
        for z in w['records']:
            if z['stage']!='relation_ca3_write':continue
            k=(z['source'],z['receipt']);req(k not in out,'duplicate actual source occurrence');out[k]=z
    return out
def trainer_credit(path):
    out={}
    for l in path.read_text().splitlines():
        w=json.loads(l)
        for z in w['records']:
            if z['stage']!='native_pair_credit':continue
            for x in z['actual']:
                k=(z['lesson_id'],x['target_position']);req(k not in out,'duplicate native pair credit');out[k]=x
    return out
def audit(receipts,initial_w,control,capture):
    from ziwago.cortex.spiking_language import _update_projector
    import inspect
    req(hashlib.sha256(Path(inspect.getsourcefile(_update_projector)).read_bytes()).hexdigest()=='42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8','exact pinned native projector')
    cc=json.loads(control.read_text());cx=json.loads(capture.read_text());tc=teacher_rows(control.with_suffix('.waves.jsonl'));tx=teacher_rows(capture.with_suffix('.waves.jsonl'))
    req(cc['seed']==cx['seed'] and cc['route']==cx['route']=='context' and cc['credit']==cx['credit']=='stock','same frozen stock owner')
    req(cc['pristine']==cx['pristine'],'same pristine digest')
    req(len(tc)==len(tx)==48,'complete same teacher schedule')
    req(tc==tx,'actual teacher W/non-W receipt parity after P59 hook')
    actual=trainer_credit(capture.with_suffix('.waves.jsonl'));req(actual==trainer_credit(control.with_suffix('.waves.jsonl')) and len(actual)==48,'actual native teacher pair/position parity')
    sources=source_rows(capture.with_suffix('.waves.jsonl'));req(len(sources)==24,'complete registered source occurrences')
    pc=panels(cc);px=panels(cx)
    req(pc.keys()==px.keys(),'same free source keys')
    owner_mismatches=[dict(key=k,control=pc[k]['owner'],capture=px[k]['owner'])for k in pc if pc[k]['owner']!=px[k]['owner']]
    def behavior(p):return {k:{f:v for f,v in q.items()if f!='owner'}for k,q in p.items()}
    req(behavior(pc)==behavior(px),'free source/full score/decision behavior parity after P59 hook')
    req(cc['waves']==cx['waves'],'wave-level stock observations parity')
    rows=[]
    with gzip.open(receipts,'rt')as f:
        for l in f:rows.append(json.loads(l))
    req(len(rows)==48,'actual complete receipt ledger')
    d=rows[0]['read']['shape'][0];req(initial_w.stat().st_size==d*V*4,'initial W raw exact size')
    W=torch.from_file(str(initial_w),shared=False,size=d*V,dtype=torch.float32).reshape(d,V)
    req(sha(W)==rows[0]['W_before'],'initial W exact raw digest')
    result=[];previous=None
    for i,(row,ref) in enumerate(zip(rows,tx)):
        req(row['owner_initial']==cx['pristine'] and row['updates_before']==rows[0]['updates_before']+sum(int(z['scored'])for z in rows[:i]),'same owner lineage and chronological update count')
        source=sources[row['source'],row['cue_occurrence']]
        req(source['input_raw_sha']==row['source_raw_sha'] and source['context']==row['context_identity'],'actual registered source raw/context receipt join')
        req(row['ticks']==list(ref['ticks']) and row['native_clock']==row['ticks'][-1],'actual native phase clock')
        req((row['lesson_id'],row['position'])==(ref['lesson_id'],ref['position']) and row['target']==ref['target'] and row['phase']==ref['role'],'same native teacher source/phase')
        req(row['W_before']==ref['w_before'] and row['W_after']==ref['w_after'],'same actual W receipt chain')
        req(previous is None or row['W_before']==previous,'consecutive writer W continuity')
        req(sha(W)==row['W_before'],'replayed actual pre-W digest')
        read=decode(row['read']);feat=decode(row['feature']);score=decode(row['scores'])
        req(len(feat)==d and len(read)==d and len(score)==V,'actual full feature/read/score sizes')
        req(torch.equal(read@W,score),'full-vocabulary score replay (not only winner)')
        scored=row['scored'];req(scored==row['eventful']==ref['scored'],'actual eventful update')
        pair=actual[row['lesson_id'],row['position']]
        req(pair['target_token_id']==row['target'] and pair['mesh_event_available']==scored and pair['loss_status']==row['loss_status'],'native teacher pair/source event join')
        if scored:
            req(row['margin']==native_margins(score,row['target']),'actual full rival margins')
            req(pair['predicted_before_update']==row['margin']['winner'] and abs(pair['loss']-float(-torch.log_softmax(score,dim=0)[row['target']]))<1e-7,'exact independently archived teacher winner and loss')
            wr=row['writer'];req(wr['operation']==source['operation'] and wr['cue_key']==source['key'],'actual writer source operation/cue join');err=decode(wr['error']);want=-torch.softmax(score,dim=0);want[row['target']]+=1
            req(torch.equal(err,want),'actual native CE replay')
            raw,applied=_update_projector(W,read,err,wr['gain'],optimizer=wr['optimizer'],weight_decay=wr['weight_decay'])
            req(abs(raw-wr['raw_norm'])<1e-8 and abs(applied-wr['actual_norm'])<1e-8 and abs(applied-row['w_applied'])<1e-8,'same actual rounded W norm')
        else:req(row['writer'] is None and row['w_applied']==0. and row['margin'] is None,'eventless no writer/margin')
        req(sha(W)==row['W_after'],'exact actual post-W replay')
        previous=row['W_after']
        meta={k:v for k,v in row.items()if k not in ('feature','read','scores','writer')}
        meta.update(pair_id=pair['pair_id'],prefix_ids=pair['prefix_ids'],native_predicted_before_update=pair['predicted_before_update'],native_loss=pair['loss'])
        for k in ('feature','read','scores'):meta[k]={a:b for a,b in row[k].items()if a!='b64'}
        if row['writer'] is not None:
            meta['writer']={k:v for k,v in row['writer'].items()if k!='error'};meta['writer']['error']={k:v for k,v in row['writer']['error'].items()if k!='b64'}
        else:meta['writer']=None
        result.append(meta)
    h=hashlib.sha256()
    with initial_w.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    req(h.hexdigest()==rows[0]['W_before'],'initial W file unchanged by private replay')
    return dict(control_seed=cc['seed'],control_positions=len(tc),captured_positions=len(rows),scored=sum(r['scored']for r in rows),free_panels=len(pc),wave_stock_parity=True,teacher_receipt_parity=True,free_panel_behavior_parity=True,strict_owner_parity=not owner_mismatches,owner_mismatches=owner_mismatches,release=False,strict_gate='PASS'if not owner_mismatches else 'FAIL_UNLOCALIZED_POST_OWNER_DIGEST',
        initial_W_sha=rows[0]['W_before'],final_W_sha=rows[-1]['W_after'],W_replay_exact=len(rows),all_full_scores_exact=len(rows),teacher_rows=result,
        boundaries='P19 stock control retains pre-existing native observer hooks; only P59 capture toggled. No candidate training, native release or runtime change.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);p.add_argument('initial_w',type=Path);p.add_argument('control',type=Path);p.add_argument('capture',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--strict',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);r=audit(a.receipts,a.initial_w,a.control,a.capture);a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    if a.strict and not r['strict_owner_parity']:raise SystemExit(2)
