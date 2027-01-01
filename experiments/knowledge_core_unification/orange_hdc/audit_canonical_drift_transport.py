"""Archived actual label-free bound vs canonical MAP frame drift."""
from pathlib import Path
import argparse,json,hashlib
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from audit_score_anchor_residual import extract,metrics
from audit_frozen_projector_drift import BLOCKS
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
    rb=replay(w,a['lessons']);cur=extract(a['evaluations']['B3'],w,A+AH+B);W=w.double();W0=w0.double()
    masks={};contexts={}
    for sid in A+AH:
        r0=x['A_map_receipts'][sid];r1=a['map_receipts'][sid]
        for k in ('literal_context','literal_identity','applied_identity','role','operation','source_revision','mask_sha'):require(r0[k]==r1[k],'same observed source mask and revision')
        require(r0['admitted']>0 and r1['admitted']>0,'actual source admitted')
        mask=identity_mask(516,r0['role'],r0['literal_context'],r0['operation'],r0['applied_identity'],'identity_context').to(torch.float32)
        require(t_sha(mask)==r0['mask_sha'],'actual recorded MAP mask SHA')
        for z in (old[sid],cur[sid]):
            f=z['f'].float();require(t_sha((f*mask)*mask)==t_sha(f),'exact physical MAP inverse')
        masks[sid]=mask.double();contexts[sid]=r0['literal_context']
    def evaluate(fit,held):
        bound=torch.stack([old[s]['f']-cur[s]['f']for s in fit]).mean(0)
        canonical=torch.stack([(old[s]['f']-cur[s]['f'])*masks[s]for s in fit]).mean(0)
        selector=torch.zeros_like(bound)
        for k in ('afferent','history','transition'):
            l,r=BLOCKS[k];selector[l:r]=1
        rows=[]
        for sid in held:
            z=cur[sid];f=z['f'];reference=old[sid]['s'];c=f+canonical*masks[sid]
            modes={'stock':f,'bound_mean':f+bound,'canonical_mean':c,'canonical_norm':c*f.norm()/c.norm().clamp_min(1e-12),'canonical_transition_bundle':f+canonical*masks[sid]*selector}
            rr={}
            for name,q in modes.items():
                rr[name]=dict(feature_l2=float((q-old[sid]['f']).norm()),W3=metrics(q@W,z['target'],reference),W0=metrics(q@W0,z['target'],reference))
            rows.append(dict(source=sid,held_wrapper=sid in AH,context=contexts[sid],modes=rr))
        return dict(train=fit,eval=held,rows=rows)
    fits={'all_train':evaluate(A,AH),'leave_context_out':[evaluate([s for s in A if contexts[s]==c],[s for s in A+AH if contexts[s]!=c])for c in sorted(set(contexts.values()))]}
    return dict(source=path.name,source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],replayed_updates=len(ra)+len(rb),actual_first_score_pins=len(old)+len(cur),fits=fits),initial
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
