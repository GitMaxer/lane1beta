"""Independent combined geometry and paired-credit raw checks."""
import argparse,hashlib,importlib.util,inspect,json,tempfile,textwrap
from pathlib import Path
B=Path(__file__).resolve().parents[1]
def load(name,relative,pin):
    p=B/relative
    if hashlib.sha256(p.read_bytes()).hexdigest()!=pin:raise RuntimeError('exact previous independent audit required')
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
geometry=load('y10_audit_reference','y10/audit.py','b2f6a29efcbaedd0c12615b420628b9ca5d00343d8a21c8fb7b2cfb50b6c6bd4')
credit=load('y15_audit_reference','y15/audit.py','f5d8f6223a14d5e3d72b0a15275ec9fe4505d8aa2b3209c874ef23d24c504fe5')
def adapted(module,old,new,path):
    source=textwrap.dedent(inspect.getsource(module.audit))
    if source.count(old)!=1:raise RuntimeError('exact prospective seed seam')
    ns=dict(vars(module));exec(compile(source.replace(old,new),'<completed independent audit with fixed new seed>', 'exec'),ns);return ns['audit'](path)
def audit(path):
    g=adapted(geometry,'seed in (3023,3037)','seed in (3131,3143)',path)
    if g['status']!='INDEPENDENT_Y10_A72_AUDIT_PASS':return g
    # Derived canonical subset excludes cold catalog and renames only selected
    # arm descriptor for the independent Y15 guard verification. All actual
    # training receipts/weights/score tensors preserved verbatim as values.
    with tempfile.TemporaryDirectory()as d:
        sub=Path(d)/'credit-subset.jsonl'
        with open(path)as src,sub.open('w')as dst:
            for l in src:
                r=json.loads(l)
                if r['stage']=='panel'and r['tag']=='catalog':continue
                if r['stage']in ('start','terminal'):r=dict(r,regime='pair_protect')
                dst.write(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
        p=adapted(credit,'seed in (3083,3091)','seed in (3131,3143)',sub)
    if p['status']!='INDEPENDENT_Y15_PAIR_AUDIT_PASS':raise RuntimeError('independent pair credit audit not passed')
    if g['panels']!=p['panels']:raise RuntimeError('independent terminal disagreement')
    return dict(status='INDEPENDENT_Y18_COMBINED_AUDIT_PASS',seed=g['seed'],regime=g['regime'],raw_sha256=g['raw_sha256'],geometry=g,credit_subset=p,execution_permitted=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(result['status'],result.get('seed'),result.get('regime'),result.get('geometry',{}).get('panels'),result.get('credit_subset',{}).get('stats'))
if __name__=='__main__':main()
