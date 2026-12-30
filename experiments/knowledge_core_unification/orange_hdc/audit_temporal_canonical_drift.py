"""Past calibration A6->B1 vs future B3 exact archived state; label-free gate."""
import argparse,json,hashlib
from pathlib import Path
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from audit_score_anchor_residual import extract,metrics
from native_identity_map import identity_mask
from native_flat_scope import require,t_sha
def run(path,archive,manifest,assets,initial=None):
    raw=path.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text())
    require(x['status']=='complete' and x['root_restored'] and x['seed']==m['seed'],'complete source exact owner')
    if initial is None:
        e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
        try:initial=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
        finally:bundle.close()
    w=initial.clone();a=x['B_arms']['identity_context'];ra=replay(w,x['A_lessons']);w0=w.clone()
    A=x['A'];AH=x['AH'];B=x['B']+x['BH'];old=extract(x['A_evaluations']['A6'],w0,A+AH)
    rb=replay(w,[l for l in a['lessons']if l['wave']==1]);mid=extract(a['evaluations']['B1'],w,A+AH+B)
    rc=replay(w,[l for l in a['lessons']if l['wave']>1]);cur=extract(a['evaluations']['B3'],w,A+AH+B)
    W=w.double();W0=w0.double();masks={};contexts={}
    for sid in A+AH:
        r0=x['A_map_receipts'][sid];r1=a['map_receipts'][sid];require(all(r0[k]==r1[k]for k in ('literal_context','literal_identity','applied_identity','role','operation','source_revision','mask_sha')),'observed source exact')
        mask=identity_mask(516,r0['role'],r0['literal_context'],r0['operation'],r0['applied_identity'],'identity_context').to(torch.float32)
        require(t_sha(mask)==r0['mask_sha'],'mask SHA')
        for z in (old[sid],mid[sid],cur[sid]):
            f=z['f'].float();require(t_sha((f*mask)*mask)==t_sha(f),'exact physical inverse')
        masks[sid]=mask.double();contexts[sid]=r0['literal_context'];require(old[sid]['target']==mid[sid]['target']==cur[sid]['target'],'target only for eval')
    def avg(fit,stage,canonical):
        return torch.stack([(old[k]['f']-stage[k]['f'])*masks[k] if canonical else old[k]['f']-stage[k]['f']for k in fit]).mean(0)
    rows=[]
    for context in sorted(set(contexts.values())):
        fit=[k for k in A if contexts[k]==context];held=[k for k in A+AH if contexts[k]!=context]
        past=avg(fit,mid,True);past_bound=avg(fit,mid,False);now=avg(fit,cur,True)
        relative=float((now-past).norm()/past.norm().clamp_min(1e-12));cosine=float(torch.nn.functional.cosine_similarity(now[None],past[None],dim=1)[0])
        admitted=bool(past.norm()>1e-8 and now.norm()>1e-8 and relative<=.25 and cosine>=.9)
        for sid in held:
            z=cur[sid];f=z['f'];reference=old[sid]['s'];p=f+past*masks[sid]
            modes={'stock':f,'past_bound':f+past_bound,'past_canonical':p,'past_guard':p if admitted else f,'current_anchor_recalibration':f+now*masks[sid]}
            rr={n:dict(W3=metrics(v@W,z['target'],reference),W0=metrics(v@W0,z['target'],reference),feature_l2=float((v-old[sid]['f']).norm()))for n,v in modes.items()}
            rows.append(dict(source=sid,fit_context=context,held_context=contexts[sid],relative_delta_change=relative,delta_cosine=cosine,admitted=admitted,modes=rr))
    return dict(source=path.name,source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],replayed_updates=len(ra)+len(rb)+len(rc),actual_first_score_pins=len(old)+len(mid)+len(cur),rows=rows),initial
def main(out,root,data,assets):
    panels=[('HDC22_NATIVE_8921.json','orange-hdc166-source8921.tdr','HDC166_SOURCE_8921.json'),('HDC22_NATIVE_9081.json','orange-hdc205-source9081.tdr','HDC205_SOURCE_9081.json'),('HDC205_NATIVE_9081.json','orange-hdc205-source9081.tdr','HDC205_SOURCE_9081.json')]
    rows=[];cache={}
    for f,a,m in panels:
        x,init=run(root/f,data/a,root/m,assets,cache.get(a));cache[a]=init;rows.append(x);print(f,x['replayed_updates'],flush=True)
    out.write_text(json.dumps(dict(status='complete',runs=rows,no_native_return=True,first_scores_only=True),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('out','root','data','assets'):p.add_argument(arg,type=Path)
    a=p.parse_args();torch.set_num_threads(1);main(a.out,a.root,a.data,a.assets)
