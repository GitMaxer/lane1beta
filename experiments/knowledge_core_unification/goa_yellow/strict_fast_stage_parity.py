"""Old/new full pool stage and pipeline exact cross-process parity."""
import os,sys,json,subprocess,ast
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
from strict_fast_parity import HERE,BASE,FAST,load,canon
def child(which):
    h,w,laws,b=load(BASE if which=='baseline' else FAST)
    from goa_yellow import pipeline,pipeline_pooled,adaptive_routing
    from goa_yellow.proofs import Query,Rule
    query=Query('конь',laws[0].head);rules=tuple(Rule.from_hkb(w,l,query.subject) for l in laws)
    conflict=w.revise(add=[replace(w.records['B3'],key='bad',obj='медь')])
    cases=[]
    for world,scope in ((w,'А'),(w,'Б'),(w,'В'),(w,'missing'),(conflict,'Б')):
        for cap in (0,1,9,16,32,64,90,128,512,1024):
            for audit in (False,True):
                for mode in adaptive_routing.Mode:
                    a,v=pipeline_pooled.pooled_stage(world,'owner',scope,query,rules,mode,cap,audit);cases.append(canon((a,v)))
                for read in (pipeline.read,pipeline_pooled.read_pooled):
                    cases.append(canon(read(world,owner='owner',scope=scope,query=query,rules=rules,budget=cap,audit_rules=audit)))
    return cases
def func_ast(path,name):
    return next(ast.dump(x,include_attributes=False) for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name)
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(child(sys.argv[-1]),ensure_ascii=False))
    else:
        script=str(Path(__file__).resolve())
        a=json.loads(subprocess.run([sys.executable,script,'--child','baseline'],check=True,capture_output=True,text=True).stdout)
        b=json.loads(subprocess.run([sys.executable,script,'--child','modified'],check=True,capture_output=True,text=True).stdout)
        assert a==b,next(((x,y) for x,y in zip(a,b) if x!=y),None)
        for f,base,patch in (('pooled_stage','pipeline_pooled.py','pooled_stage_core.py'),('_pooled','pipeline_pooled.py','pooled_stage_core.py'),('_limit','pipeline.py','pooled_stage_core.py'),('read_pooled','pipeline_pooled.py','pipeline_pooled.py'),('read','pipeline.py','pipeline.py'),('read_path','path_read.py','path_read.py')):
            assert func_ast(BASE/'goa_yellow'/base,f)==func_ast(FAST/'goa_yellow'/patch,f),f
        out={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'cases':len(a),'exact_result_parity':len(a),'unchanged_function_ast':['_pooled','pooled_stage','_limit','read_pooled','read','read_path'],'canonical_sha256':sha256(json.dumps(a,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()}
        Path(os.environ.get('GOA_STRICT_RESULT',str(HERE/'STRICT_FAST_STAGE_PARITY.json'))).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out)
