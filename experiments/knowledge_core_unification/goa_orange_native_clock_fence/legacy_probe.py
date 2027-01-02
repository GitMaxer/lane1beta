"""Run exact pinned historical clock lease code in isolated component subprocess."""
import ast,types,sys,json
from pathlib import Path
from hashlib import sha256
from ziwago.memory.dual_hippocampus import ThetaClock


def run(root,pins):
    root=Path(root);files={}
    for key in ('orange_context/native_flat_scope.py','orange_hdc/theta_budget.py','orange_hdc/recall_clock_lease.py'):
        f=root/key;raw=f.read_bytes()
        if sha256(raw).hexdigest()!=pins[key]:raise ValueError('legacy source pin mismatch')
        files[key]=(f,raw)
    # NativeFlatScope imports unrelated CA3 pilot graph/writer dependencies.
    # Only its actual pure require function is needed; compile exact original
    # AST helper in this isolated child, no substitute behavior or runtime edit.
    f,raw=files['orange_context/native_flat_scope.py'];node=next(x for x in ast.parse(raw,filename=str(f)).body if type(x)is ast.FunctionDef and x.name=='require')
    mod=types.ModuleType('native_flat_scope');exec(compile(ast.Module(body=[node],type_ignores=[]),str(f),'exec'),mod.__dict__);sys.modules['native_flat_scope']=mod
    for name in ('theta_budget','recall_clock_lease'):
        f,raw=files['orange_hdc/'+name+'.py'];mod=types.ModuleType(name);mod.__file__=str(f);sys.modules[name]=mod;exec(compile(raw,str(f),'exec'),mod.__dict__)
    old=sys.modules['recall_clock_lease'];rows=[]
    for mode in ('token','fast','baseline'):
        for action in ('reset_state','configure_same'):
            owner,scope=object(),object();clock=ThetaClock(mode=mode,cycle_steps=8)
            for _ in range(3):clock.step(token_event=True)
            lease=old.issue(owner,scope,'a'*64,clock,10,(1,),(.4,),64)
            begin=old.current(lease,owner,scope,'a'*64,clock,10)
            clock.reset_state()if action=='reset_state'else clock.configure(mode,8)
            reset=old.current(lease,owner,scope,'a'*64,clock,11)
            for _ in range(3):clock.step(token_event=True)
            again=old.current(lease,owner,scope,'a'*64,clock,14)
            rows.append(dict(mode=mode,action=action,before=begin,after_reset=reset,after_aba=again))
    return dict(rows=rows,component_clock_steps_only=True,native_ticks=0,execution_permitted=False)

if __name__=='__main__':
    pins=json.loads((Path(__file__).parent/'SOURCE_PINS.json').read_text())['legacy_files'];print(json.dumps(run(sys.argv[1],pins),indent=2))
