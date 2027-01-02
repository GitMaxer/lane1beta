"""Frozen actual GY24 cap fail-open and correction reproduction."""
import argparse,sys,json,subprocess
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
HERE=Path(__file__).parent
def child(snapshot,hkb_core):
    sys.path.insert(0,str(Path(snapshot).resolve()))
    from goa_yellow import cognitive_menu as M,fast_menu as F
    from goa_yellow.hkb_direct import bind_hkb_read
    from goa_yellow.benchmark_proofs_hkb import load_core
    from goa_yellow.proofs import Query
    from goa_yellow.extraction import GraphRequest
    from goa_yellow.resource_shadow_feedback import ResourceShadowFeedback,HINT_ORIGIN,HINT_FEE
    from goa_yellow.structural_shadow_feedback import StructuralUtility
    h=load_core(str(Path(hkb_core).resolve()));b=bind_hkb_read(h.read);owner='fit_owner_0';w=h.Map({'a':'T','b':'T'},(h.Role('x','T','T',False),),(h.Fact('row','C','a','x','b','src'),))
    i=M.RelationIntent(owner,w.version,'C',Query('a','x'))
    class Inflated(M.ResourceHint):
        def limit(self,base,owner,generation):return base+1024
    class Spoof:
        def __eq__(self,other):return True
        def __ne__(self,other):return False
    rows=[]
    for name in ('subclass','instance_method','spoof_owner'):
        for menu in (M,F):
            cap=128 if name=='spoof_owner' else 0
            hint=Inflated(owner,w.version,0,256) if name=='subclass' else M.ResourceHint(Spoof(),w.version,256,0) if name=='spoof_owner' else M.ResourceHint(owner,w.version,0,256)
            if name=='instance_method':object.__setattr__(hint,'limit',lambda *args:1024)
            r=menu.dispatch(w,i,budget=cap,resources=hint,hkb_binding=b)
            rows.append({'test':name,'menu':menu.__name__,'base':cap,'effective':r.effective_budget,'charged':r.charged,'status':r.status,'reason':r.reason,'positive_observed':r.status=='fact'})
    req=GraphRequest(owner,w.version,'C',('x',),subjects=('a',),expected_scope_version=w.scope_versions['C'])
    g=M.GraphIntent(req,'compatibility_interval','escrow_cover')
    groups={f'{part}_owner_{j}':part for part in ('fit','cal','gate','held') for j in range(2)}
    c=ResourceShadowFeedback(b,groups,utility=StructuralUtility('compatibility_interval',2,16384),challenger='incremental_partition',resource_origin=HINT_ORIGIN)
    hint=M.ResourceHint(owner,w.version,0,256);object.__setattr__(hint,'limit',lambda *args:100000)
    grants=[];orig=c._arm_structural
    def arm(*args,**kw):
        grants.append(args[2]);return orig(*args,**kw)
    try:
        with patch.object(c,'_arm_structural',side_effect=arm):r=c.observe_hint(w,g,cap=HINT_FEE,hint=hint)
        shadow={'status':r.status,'reason':r.reason,'charged':r.charged,'receipt':r.receipt is not None}
    except Exception as e:shadow={'exception':type(e).__name__,'reason':str(e)}
    shadow['caller_cap_per_arm']=HINT_FEE;shadow['actual_grants']=grants
    return {'dispatch':rows,'shadow':shadow}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--patched',required=True);p.add_argument('--hkb-core',required=True);p.add_argument('--output');p.add_argument('--child',choices=('baseline','patched'));args=p.parse_args()
    assert sha256(Path(args.hkb_core).read_bytes()).hexdigest()=='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
    if args.child:print(json.dumps(child(args.base if args.child=='baseline' else args.patched,args.hkb_core)))
    else:
        script=str(Path(__file__).resolve())
        common=[sys.executable,script,'--base',args.base,'--patched',args.patched,'--hkb-core',args.hkb_core]
        a=json.loads(subprocess.run(common+['--child','baseline'],check=True,capture_output=True,text=True).stdout)
        b=json.loads(subprocess.run(common+['--child','patched'],check=True,capture_output=True,text=True).stdout)
        assert all(r['positive_observed'] for r in a['dispatch'])
        assert all(not r['positive_observed'] and r['charged']==0 and r['effective']==0 for r in b['dispatch'])
        assert a['shadow']['actual_grants']==[100000,100000] and b['shadow']['actual_grants']==[]
        out={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'baseline':a,'patched':b}
        if args.output:Path(args.output).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
        print(json.dumps(out,indent=2,sort_keys=True))
