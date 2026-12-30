"""Past calibration A6->B1 vs future B3 exact archived state; label-free gate."""
import argparse,json,hashlib,time,statistics
from pathlib import Path
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from audit_score_anchor_residual import extract,metrics
from native_identity_map import identity_mask
from native_flat_scope import require,t_sha
from scorer_freshness import certificate,pack_delta,unpack_delta,mixed_delta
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
        require(r0['admitted']>0 and r1['admitted']>0,'actual source admitted')
        mask=identity_mask(516,r0['role'],r0['literal_context'],r0['operation'],r0['applied_identity'],'identity_context').to(torch.float32)
        require(t_sha(mask)==r0['mask_sha'],'mask SHA')
        for z in (old[sid],mid[sid],cur[sid]):
            f=z['f'].float();require(t_sha((f*mask)*mask)==t_sha(f),'exact physical inverse')
        masks[sid]=mask.double();contexts[sid]=r0['literal_context'];require(old[sid]['target']==mid[sid]['target']==cur[sid]['target'],'target only for eval')
    def avg(fit,stage,canonical):
        return torch.stack([(old[k]['f']-stage[k]['f'])*masks[k] if canonical else old[k]['f']-stage[k]['f']for k in fit]).mean(0)
    rows=[];gates=[];timing=[]
    wmax=float(W.norm(dim=0).max())
    def check(sid,stale,fresh):
        f=cur[sid]['f'];mask=masks[sid]
        s=(f+stale*mask)@W;delta=((fresh-stale)*mask)@W
        ref=(f+fresh*mask)@W
        c=certificate(s,delta)
        require(not c['certified'] or int(s.argmax())==int(ref.argmax()),'independent exact full winner check')
        require(float((s+delta-ref).abs().max())<c['slack'],'numeric decomposition residual')
        return dict(**c,agreement=int(s.argmax())==int(ref.argmax()))
    for context in sorted(set(contexts.values())):
        fit=[k for k in A if contexts[k]==context];held=[k for k in A+AH if contexts[k]!=context]
        require(len(fit)==2,'fixed two TRAIN canaries')
        past=avg(fit,mid,True)
        def canary_gate():
            return [check(s,past,avg([t for t in fit if t!=s],cur,True))for s in fit]
        def refresh():
            return avg(fit,cur,True)
        checks=canary_gate();now=refresh();admit=all(c['certified']for c in checks)
        gates.append(dict(fit=fit,context=context,admitted=admit,canaries=checks))
        # Equal measured input rows, same receiving rows, no physical acquisition or IO.
        def timed(fn):
            fn();samples=[]
            for _ in range(5):
                t=time.perf_counter();fn();samples.append((time.perf_counter()-t)*1e3)
            return statistics.median(samples)
        def stale_path():
            cs=canary_gate();c=past if all(z['certified']for z in cs) else refresh()
            return [(cur[s]['f']+c*masks[s])@W for s in held]
        def refresh_path():
            c=refresh();return [(cur[s]['f']+c*masks[s])@W for s in held]
        timing.append(dict(context=context,stale_gate_ms=timed(stale_path),refresh_ms=timed(refresh_path)))
        gaps=[]
        for sid in fit:
            cross=avg([t for t in fit if t!=sid],cur,True)
            top=((cur[sid]['f']+cross*masks[sid])@W).topk(2).values
            gaps.append(float(top[0]-top[1]))
        qm,mixed=mixed_delta(now,wmax,.5*min(gaps))
        quant={b:(pack_delta(now,b),) for b in (4,8)}
        for sid in held:
            z=cur[sid];f=z['f'];m=masks[sid];reference=old[sid]['s']
            modes={'stock':f,'stale':f+past*m,'refresh':f+now*m,'selected':f+(past if admit else now)*m}
            rr={n:metrics(v@W,z['target'],reference) for n,v in modes.items()}
            qq={}
            refscore=modes['refresh']@W
            for b,(packed,) in quant.items():
                q=unpack_delta(packed);score=(f+q*m)@W;err=float((q-now).norm());bound=2*wmax*err
                gap=float(score.topk(2).values[0]-score.topk(2).values[1]);slack=1e-10*max(1.,float(score.abs().max()),float(refscore.abs().max()))
                cert=gap>bound+slack;agreement=int(score.argmax())==int(refscore.argmax())
                require(not cert or agreement,'quantized norm winner certificate')
                qq[str(b)]=dict(payload=len(packed[0])+packed[1].numel()*8+12,fp64_bytes=now.numel()*8,vector_error=err,score_range_bound=bound,gap=gap,certified=cert,agreement=agreement,metric=metrics(score,z['target'],reference))
            ms=(f+qm*m)@W;mg=float(ms.topk(2).values[0]-ms.topk(2).values[1]);slack=1e-10*max(1.,float(ms.abs().max()),float(refscore.abs().max()))
            cert=mg>mixed['bound']+slack;agree=int(ms.argmax())==int(refscore.argmax())
            require(not cert or agree,'mixed norm certificate')
            qq['mixed']=dict(**mixed,gap=mg,certified=cert,agreement=agree,metric=metrics(ms,z['target'],reference))
            rows.append(dict(source=sid,fit_context=context,held_context=contexts[sid],held_wrapper=sid in AH,canary_admitted=admit,diagnostic_held_agreement=check(sid,past,now),modes=rr,quant=qq))
    return dict(source=path.name,source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],replayed_updates=len(ra)+len(rb)+len(rc),actual_first_score_pins=len(old)+len(mid)+len(cur),rows=rows,gates=gates,timing=timing),initial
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
