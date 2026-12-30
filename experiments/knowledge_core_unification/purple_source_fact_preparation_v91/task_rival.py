"""Read-only actual P77 donor rival contrast; evaluator IDs used only offline."""
import argparse,base64,gzip,hashlib,json
from pathlib import Path
import numpy as np

DONOR_SHA='db5667b2b3ba7d8cd3c7d035d0b158a894e7911f50a64a50743df28cc8dc1b7f'
P77_SHA='c4b69bd2efa0a4ba08433c80f7716a3803b1483ff7f7868b7871d76ba3cd61f5'
def need(v,m):
    if not v:raise RuntimeError(m)
def parse_scores(p):
    r=p['ranks'][0];b=base64.b64decode(r['score_f32_b64'],validate=True)
    t=next(z for z in p['scoped']if z['stage']=='relation_token_result'and z['pos']==0)
    need(b==base64.b64decode(t['score_f32_b64'],validate=True)and hashlib.sha256(b).hexdigest()==r['score_f32_sha256']==t['score_f32_sha256'],'independent full native scores')
    s=np.frombuffer(b,dtype='<f4').astype(np.float64);need(s.shape==(50257,)and np.isfinite(s).all()and r['eventful']and int(s.argmax())==r['winner']==t['raw_winner'],'actual full-vocab native event/winner')
    return s

def run(raw,p77):
    h=hashlib.sha256();source={};lines=0
    with gzip.open(raw,'rb')as f:
        for b in f:
            h.update(b);lines+=1;x=json.loads(b)
            if x.get('stage')=='panel'and x['tag']=='ordinary':source[x['key']]=x
    need(hashlib.sha256(p77.read_bytes()).hexdigest()==P77_SHA,'exact P77 paired diagnostic');r=json.load(open(p77));need(h.hexdigest()==DONOR_SHA==r['raw_sha']and len(source)==22 and lines==r['lines'],'exact P60 donor archive')
    pairs=[]
    for p in r['pairs']:
        a,b=(source[k]for k in p['keys']);s,t=parse_scores(a),parse_scores(b);ta,tb=a['expected'][0],b['expected'][0]
        need(ta!=tb and ta!=50256 and tb!=50256 and p['same_source_key']and p['same_row']and p['read_distinct']and p['score_distinct'],'exact held counterpart')
        qa,qb=(next(z for z in v['scoped']if z['stage']=='relation_query_begin')for v in (a,b))
        ra,rb=(next(z for z in v['scoped']if z['stage']=='relation_selected')for v in (a,b))
        need(qa['key']==qb['key'] and qa['context']!=qb['context'] and qa['receipt']!=qb['receipt'] and ra['row']==rb['row'] and ra['selected_sha']==rb['selected_sha'] and ra['authority'] and rb['authority'] and a['ranks'][0]['feature_sha256']!=b['ranks'][0]['feature_sha256'],'independent exact native source/read distinction')
        c=float(s[ta]-s[tb]);d=float(t[ta]-t[tb]);n=float(np.linalg.norm(t-s));change=d-c
        need(n>0 and (int(s.argmax())==int(t.argmax()))==p['same_winner'],'distinct score and actual global winner')
        pairs.append(dict(keys=p['keys'],evaluator_targets=[ta,tb],same_actual_winner=int(s.argmax())==int(t.argmax()),winners=[int(s.argmax()),int(t.argmax())],
                          both_first_native_trace_unique=p['first_trace']==['unique','unique'],first_targetA_minus_B=c,second_targetA_minus_B=d,
                          actual_context_pair_margin_shift=change,direction_intended_change=change<0,desired_contrast_crossing=c>0>d,any_strict_crossing=c*d<0,
                          all_scores_delta_l2=n,rival_contrast_absolute_projection_ratio=abs(change)/(np.sqrt(2)*n),
                          read_sha=[a['ranks'][0]['feature_sha256'],b['ranks'][0]['feature_sha256']],full_score_sha=[a['ranks'][0]['score_f32_sha256'],b['ranks'][0]['score_f32_sha256']]))
    return {'scope':'descriptive evaluator-only native P60/P77 first read/full score rival contrast; not W or population subspace inference; not a new experiment',
            'raw_sha':h.hexdigest(),'p77_sha':P77_SHA,'pairs':pairs,'summary':{'pairs':len(pairs),'same_actual_winner':sum(x['same_actual_winner']for x in pairs),
                        'both_first_trace_unique':sum(x['both_first_native_trace_unique']for x in pairs),'all_scores_changed':sum(x['all_scores_delta_l2']>0 for x in pairs),
                        'intended_margin_shift':sum(x['direction_intended_change']for x in pairs),'desired_crossing':sum(x['desired_contrast_crossing']for x in pairs),
                        'any_crossing':sum(x['any_strict_crossing']for x in pairs),'ratio_range':[min(x['rival_contrast_absolute_projection_ratio']for x in pairs),max(x['rival_contrast_absolute_projection_ratio']for x in pairs)]}}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('p77',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps(run(a.raw,a.p77),sort_keys=True,indent=2,allow_nan=False)+'\n')
