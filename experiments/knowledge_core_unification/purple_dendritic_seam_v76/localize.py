"""One-mechanism-at-a-time detached native dendritic diagnostics; no installed runtime edits."""
import argparse,collections,gzip,hashlib,inspect,json,math,statistics,sys,textwrap,types
from pathlib import Path
import torch
from ziwago.core.dendrite import DendriticTree
NATIVE='2ef59005ca505b76a4092f927aa0299fb65716b833dfe2ff4eadfdfbae281523'
PANEL='c5b6357e5c1aefd2c0ab045e1479d40f98508397da75a77a91873493ae8a8249'
P71_CODE='25f53596d8faf3c265f582aa02bbd7c781ca19f4c63fdead44b1aad0fd6adabe'
P71_RESULT='0f3efad161b2e9406ae5fc78b7f381f1bad8ea76f515738f0fb32c5ba5335ab5'
COMMON=('stock','cascade_no_mix','cascade_sign_sham','no_plateau_drive','no_Mg_drive','center_basal','soma_linear_clamp','alpha_roll')
MODES={'primary':COMMON,'stress':COMMON+('apical_disabled','apical_common_sham')}
CLONES={
 'cascade_no_mix':('n_branch_in = torch.tanh(n_branch_in) @ self.w_branch_cascade.to(x_in.device).t()','n_branch_in = torch.tanh(n_branch_in)'),
 'cascade_sign_sham':('n_branch_in = torch.tanh(n_branch_in) @ self.w_branch_cascade.to(x_in.device).t()','n_branch_in = torch.tanh(n_branch_in) @ (2.0 * torch.eye(self.k, device=x_in.device, dtype=x_in.dtype) - self.w_branch_cascade.to(x_in.device)).t()'),
 'no_plateau_drive':('1.0 + 1.5 * mg_branch_gate + 2.0 * on','1.0 + 1.5 * mg_branch_gate'),
 'no_Mg_drive':('1.0 + 1.5 * mg_branch_gate + 2.0 * on','1.0 + 2.0 * on'),
 'soma_linear_clamp':('somatic_integrated = 8.0 * torch.tanh(0.18 * linear_sum + 0.025 * (linear_sum ** 2))','somatic_integrated = linear_sum.clamp(0.0, 8.0)'),
}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def fsha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clone(mode):
    original=DendriticTree.step
    source=textwrap.dedent(inspect.getsource(original));patched=source
    if mode!='vanilla_clone':
        old,new=CLONES[mode]
        need(source.count(old)==1,'unique controlled native source seam')
        index=source.index(old);patched=source[:index]+new+source[index+len(old):]
        need(patched[:index]+old+patched[index+len(new):]==source,'one controlled ablation only')
    ns=dict(original.__globals__)
    exec(compile(patched,'<isolated-P76-'+mode+'>','exec'),ns)
    return ns['step'],hashlib.sha256(patched.encode()).hexdigest()
def families(rows,pairs):
    fam=sorted({tuple(sorted(x['pair']))for x in rows});need(len(fam)==2,'two independent source families in fixed fixture')
    return {('development'if i==0 else'held'):{k:[(a,b)for a,b in ids if tuple(sorted(rows[a]['pair']))==f and tuple(sorted(rows[b]['pair']))==f]for k,ids in pairs.items()}for i,f in enumerate(fam)}
def pairmetric(x,ids):
    # Mean normalized L2 and raw L2 plus exact alias, no labels in computation.
    z=x.double().reshape(len(x),-1);i=torch.tensor([k for k,j in ids]);j=torch.tensor([j for k,j in ids])
    d=(z[i]-z[j]).norm(dim=1);den=(z[i].square().sum(1)+z[j].square().sum(1)).sqrt()
    rel=torch.where(den>0,d/den,torch.zeros_like(d))
    return dict(pairs=len(ids),relative_mean=float(rel.mean()),L2_mean=float(d.mean()),exact_aliases=int((d==0).sum()))
def snapshot(tree,x,soma,pairs,z,mode):
    raw=x@(tree.w_syn*(torch.arange(tree.k)[:,None]==tree.mask[None,:]).float()).t()
    cascade=torch.tanh(raw)
    if mode!='cascade_no_mix':
        matrix=tree.w_branch_cascade
        if mode=='cascade_sign_sham':
            altered=2.*torch.eye(tree.k)-matrix
            need(torch.equal(matrix.square(),altered.square()),'exact norm-matched cascade sign sham')
            matrix=altered
        cascade=cascade@matrix.t()
    linear=(tree._last_branch_act*tree.alpha.unsqueeze(0)).sum(-1)
    expected=linear.clamp(0.,8.)if mode=='soma_linear_clamp'else (8.*torch.tanh(.18*linear+.025*linear.square())).clamp(0.,8.)
    need(torch.equal(expected,soma),'exact reconstructed alpha sum -> actual native soma output')
    stages={'raw':raw,'cascade':cascade,'branch_v':tree.branch_v+70.,'plateau':tree.plateau,'drive':tree._last_branch_act,'linear_sum':linear,'soma':soma}
    o=dict(hashes=dict(raw=z.sha(raw),cascade=z.sha(cascade),branch_v=z.sha(tree.branch_v),plateau=z.sha(tree.plateau),drive=z.sha(tree._last_branch_act),linear_sum=z.sha(linear),soma=z.sha(soma)),
        plateau_fraction=float(tree._last_on.mean()),soma_saturated=float((soma>=7.99).float().mean()),mean_soma=float(soma.mean()),stages={})
    for k,v in stages.items():
        o['stages'][k]={fam:{fac:pairmetric(v,ids)for fac,ids in group.items()}for fam,group in pairs.items()}
    return o
def run_one(z,rows,base,x,seed,layout,regime,mode,pairs):
    gain=1. if regime=='primary'else 4.;gate='neutral'if regime=='primary'else'source_context'
    if mode=='apical_disabled':gate='neutral'
    if mode=='apical_common_sham':gate='common_sham'
    tree=DendriticTree(z.N,z.D,n_branch=z.K,seed=seed);counts=z.masked(tree,layout);need(counts==torch.bincount(DendriticTree(z.N,z.D,n_branch=z.K,seed=seed).mask,minlength=7).tolist(),'same native fan-in')
    x=x*gain;ap=torch.stack([z.apical(r,gate)for r in rows]);s=torch.zeros(len(rows),z.N)
    control_weights=[z.sha(t)for t in (tree.w_syn,tree.alpha,tree.w_branch_cascade,tree.w_apical_gate)]
    if mode=='alpha_roll':
        a=tree.alpha.clone();tree.alpha=tree.alpha.roll(1,dims=-1)
        need(torch.equal(torch.sort(a,dim=-1).values,torch.sort(tree.alpha,dim=-1).values),'matched per-neuron alpha multiset')
    if mode=='center_basal':tree.center_basal_drive=True
    if mode in CLONES or mode=='vanilla_clone':
        func,digest=clone(mode);step=types.MethodType(func,tree)
    else:step=tree.step;digest='native'
    tree.strict_event_integrity=True;tree.reset_state(len(rows))
    snaps={}
    for tick in range(1,33):
        rc=[];out=step(x,s,apical_potential=ap,dt=1.,plateau_receipt=rc)
        need(len(rc)==1 and torch.equal(rc[0],tree._last_on.bool()),'actual native plateau receipt')
        if tick in (4,32):snaps[str(tick)]=snapshot(tree,x,out,pairs,z,mode)
    after=[z.sha(t)for t in (tree.w_syn,tree.alpha,tree.w_branch_cascade,tree.w_apical_gate)]
    need(after[0]==control_weights[0]and after[2:]==control_weights[2:]and (mode=='alpha_roll'or after[1]==control_weights[1]),'no learning or other parameter mutation')
    return dict(seed=seed,layout=layout,regime=regime,mode=mode,source_clone_sha=digest,input_sha=z.sha(x),apical_sha=z.sha(ap),snapshots=snaps)
def validate_scope(r,ref):
    for t,q in r['snapshots'].items():
        a=q['hashes'];b=ref['snapshots'][t]['hashes'];m=r['mode']
        need(a['raw']==b['raw'] and r['input_sha']==ref['input_sha'],'same actual supplied component input')
        if m not in ('cascade_no_mix','cascade_sign_sham'):
            need(a['cascade']==b['cascade']and a['branch_v']==b['branch_v'],'same unaffected cascade and branch voltage')
        if m not in ('cascade_no_mix','cascade_sign_sham','apical_disabled','apical_common_sham'):
            need(a['plateau']==b['plateau'],'same unaffected native plateau timer')
        if m in ('soma_linear_clamp','alpha_roll','vanilla_clone'):
            need(a['drive']==b['drive'],'same unaffected native branch drive')
        if m in ('soma_linear_clamp','vanilla_clone'):need(a['linear_sum']==b['linear_sum'],'same unaffected linear soma input')
        if m=='vanilla_clone':need(a==b,'exact vanilla native clone')
def run(p71dir):
    need(fsha(inspect.getsourcefile(DendriticTree))==NATIVE,'exact native DendriticTree')
    need(fsha(p71dir/'zoning.py')==P71_CODE and fsha(p71dir/'SOURCE_PANEL.json')==PANEL and fsha(p71dir/'RESULTS.json.gz')==P71_RESULT,'exact P71 inputs')
    sys.path.insert(0,str(p71dir));import zoning as z
    rows=json.loads((p71dir/'SOURCE_PANEL.json').read_text())['rows'];base=torch.stack([z.decode(q['base'])for q in rows]);pairs=families(rows,z.pairsets(rows));need(all(len(ids)==8 for fam in pairs.values()for ids in fam.values()),'fixed family matched pair count8')
    with gzip.open(p71dir/'RESULTS.json.gz','rt')as f:p71=json.load(f)
    refs={(r['seed'],r['layout'],r['apical'],r['gain']):r for r in p71['runs']}
    out=[];parity=0;scopechecks=0
    for seed in z.SEEDS:
        c=torch.bincount(DendriticTree(z.N,z.D,n_branch=z.K,seed=seed).mask,minlength=z.K).tolist()
        xx=torch.stack([z.typed_input(r,x,c)for r,x in zip(rows,base)])
        for layout in ('stock_typed','typed','deranged'):
            for regime in ('primary','stress'):
                ref=run_one(z,rows,base,xx,seed,layout,regime,'stock',pairs);out.append(ref)
                gain=1. if regime=='primary'else 4.;ap='neutral'if regime=='primary'else'source_context'
                p=refs[seed,layout,ap,gain]
                for t,q in ref['snapshots'].items():
                    prev=p['snapshots'][t];a=q['hashes']
                    need(a['raw']==prev['raw_sha']and a['branch_v']==prev['branch_v_sha']and a['plateau']==prev['plateau_sha']and a['drive']==prev['drive_sha']and a['soma']==prev['soma_sha'],'exact P71 prior native reference stock')
                    parity+=1
                # Vanilla source clone on fixed first seed and all reference layouts/regimes.
                if seed==z.SEEDS[0]:
                    q=run_one(z,rows,base,xx,seed,layout,regime,'vanilla_clone',pairs);validate_scope(q,ref);scopechecks+=1
                for mode in MODES[regime][1:]:
                    q=run_one(z,rows,base,xx,seed,layout,regime,mode,pairs);validate_scope(q,ref);scopechecks+=1;out.append(q)
    return dict(scope='isolated actual native DendriticTree and one-equation source clones; fabricated component typed lanes, no actual x_ff/native owner',P71_reference_snapshot_hash_matches=parity,intervention_scope_checks=scopechecks,runs=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('p71',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a.out.write_text(json.dumps(run(a.p71),indent=2,allow_nan=False)+'\n')
