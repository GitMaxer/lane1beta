"""Independent exact actual raw/signed credit and archived query score audit."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from native_flat_scope import require,t_sha
from relation_acquisition import A,AH,B,BH,EOS

def run(signed,reference,archive,manifest,assets):
    raw=signed.read_bytes();rr=reference.read_bytes();x=json.loads(raw);r=json.loads(rr);m=json.loads(manifest.read_text())
    require(x['status']==r['status']=='complete' and x['root_restored'] and r['root_restored'] and x['root_sha']==r['root_sha'] and x['seed']==r['seed']==m['seed']==9081 and x['reference_sha']==hashlib.sha256(rr).hexdigest(),'terminal exact historical challenge')
    require(x['B_arms']['identity_context']['repeat_exact'],'actual same-owner ON exact repeat')
    e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
    try:initial=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
    finally:bundle.close()
    out=dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),reference_sha=hashlib.sha256(rr).hexdigest(),initial_derived_W=t_sha(initial),arms={},no_independent_final_W_pin=True,no_physical_replay=True,no_native_return=True)
    Ws={};Fs={}
    def score_panel(values,w):
        count=0;skips=0;features={}
        for sid,q in values.items():
          for row in q['rows']:
            if 'feature'not in row or not row['eventful']:skips+=1;continue
            f=torch.tensor(row['feature'],dtype=torch.float32);require(t_sha(f)==row['feature_sha'],'actual feature bytes');s=f@w
            require(t_sha(s)==row['scores_sha'] and int(s.argmax())==row['winner'],'actual complete archived 50,257 score digest')
            if row['position']==0:features[sid]=(f,row['target'])
            count+=1
        return dict(exact_score_rows=count,unavailable_or_eventless=skips,first_features=len(features)),features
    for name,z in (('raw',r),('signed',x)):
        w=initial.clone();a=z['B_arms']['identity_context'];checks={};records=0;t=time.perf_counter()
        checks['0'],_=score_panel(z['A_evaluations']['0'],w)
        for e1 in (2,4,6):
            lessons=[l for l in z['A_lessons'] if e1-1<=l['wave']<=e1];rows=replay(w,lessons);records+=len(rows)
            key='A'+str(e1);checks[key],_=score_panel(z['A_evaluations'][key],w)
        checks['B_zero'],_=score_panel(a['B_zero'],w)
        for k,filter_ in (('B1',lambda l:l['wave']==1),('B3',lambda l:l['wave']>1)):
            rows=replay(w,[l for l in a['lessons']if filter_(l)]);records+=len(rows)
            checks[k],f=score_panel(a['evaluations'][k],w)
            if k=='B3':Fs[name]=f
        if name=='signed':
            checks['raw_code_off'],_=score_panel(a['raw_code_off'],w)
            checks['signed_code_on'],_=score_panel(a['signed_code_on'],w)
        Ws[name]=w;out['arms'][name]=dict(scored_update_records=records,derived_final_W=t_sha(w),score_checks=checks,seconds=time.perf_counter()-t)
    src=tuple(A+AH+B+BH);require(tuple(Fs['raw'])==tuple(Fs['signed'])==src,'all 12 actual eventful first feature receipts')
    cross={};rows=[]
    for sid in src:
        f0,y=Fs['raw'][sid];f1,y1=Fs['signed'][sid];require(y==y1,'fixed same-source first target')
        scores={(n,k):f@w for n,w in Ws.items()for k,f in (('raw',f0),('signed',f1))}
        for (n,k),s in scores.items():
            dest=cross.setdefault(n+'_W_'+k+'_feature',dict(A=0,B=0,total=0))
            correct=int(s.argmax())==y;dest['A' if sid in A+AH else 'B']+=correct;dest['total']+=correct
        ref_scores=scores['raw','raw'];others=ref_scores.clone();others[y]=-torch.inf;rival=int(others.argmax())
        parts={}
        for ri in sorted({rival,EOS}):
            mar={k:float(v[y]-v[ri])for k,v in scores.items()}
            # symmetric split of the interaction, with mathematical residual
            w_part=.5*((mar['signed','raw']-mar['raw','raw'])+(mar['signed','signed']-mar['raw','signed']))
            f_part=.5*((mar['raw','signed']-mar['raw','raw'])+(mar['signed','signed']-mar['signed','raw']))
            delta=mar['signed','signed']-mar['raw','raw'];require(abs(w_part+f_part-delta)<1e-7,'exact symmetric two-factor margin decomposition')
            parts[str(ri)]=dict(delta=delta,W_part=w_part,feature_part=f_part)
        rows.append(dict(source=sid,target=y,raw_rival=rival,first_winners={n+'_W_'+k+'_feature':int(v.argmax())for (n,k),v in scores.items()},margins=parts))
    out.update(archived_first_cross=cross,first_margin_attribution=rows)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('signed','reference','archive','manifest','assets','out'):p.add_argument(arg,type=Path)
    a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.signed,a.reference,a.archive,a.manifest,a.assets),indent=2)+'\n')
