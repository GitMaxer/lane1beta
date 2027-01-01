"""P84 exact P19/P59 arm pair, identical detached owner-state inventory in both."""
import argparse,contextlib,gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch

P59={'run.py':'3c6da32ee9ccad1923acb6b1ade01c4481ab90032278804f50e7f83ea150a024','capture.py':'d1445e3c04e0c044ff9721934bb5595af7568ea4d45f3afd3e09774a898fa1d2','audit.py':'aaf59cecf6cd144759c02ca24e25fadde9488b342d7867943026bf5ffaa92faf'}
P19='4c6f37368e6428182309d61711d42f951a6c93b9e7a40756b666f73e03901cb6'
FLAT='65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'
NATIVE_HASH='feb39e6d0ee32e9f0673c43e9325b209ab4a34b922a1ad6cdc76751f868dbc5d'
PROBE='794ea6171db19524d6a2fb58da8e895b14ac359cdfe5187d47c72573759f9d7a'
def need(ok,msg):
    if not ok: raise ValueError(msg)
def fsha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def inventory(tree,digest):
    """No mutation. Include type and ordered keys/container shape, every leaf including RNG."""
    rows=[];memo={}
    def visit(v,path):
        kind=type(v).__name__
        if isinstance(v,dict):
            keys=[(digest(k),repr(k))for k in v]
            need(len(set(k[0]for k in keys))==len(keys),'dictionary key hash uniqueness')
            rows.append(dict(path=path,type='dict',keys=[k[0]for k in sorted(keys)]))
            for k in sorted(v,key=lambda k:digest(k)):
                visit(v[k],path+[[digest(k),repr(k)]])
        elif isinstance(v,(list,tuple)):
            rows.append(dict(path=path,type=kind,length=len(v)))
            for i,x in enumerate(v):visit(x,path+[i])
        elif isinstance(v,torch.Tensor):
            # Repeated actual exported tensor references are immutable during measurement.
            h=memo.get(id(v))
            if h is None:h=digest(v);memo[id(v)]=h
            rows.append(dict(path=path,type='tensor',dtype=str(v.dtype),shape=list(v.shape),sha=h))
        else:
            d=dict(path=path,type=kind,sha=digest(v))
            if isinstance(v,str)and len(v)<256 and ('T'in v and ('+00:00'in v or v.endswith('Z'))):d['iso_literal']=v
            rows.append(d)
    visit(tree,[])
    return rows
def snap(core,nr,label,path):
    from ziwago.organism.trainer_handoff import data_sha256
    versions={};snap=core.export_runtime_state(reuse_tensors=True,versions=versions)
    full=data_sha256(snap);roots={k:data_sha256(v)for k,v in snap.items()}
    rc=inventory(snap,data_sha256)
    need(all(t._version==v for t,v in versions.values()),'no export tensor modified while read')
    need(nr.digest(core)==full,'strict owner unchanged by read-only inventory')
    result=dict(label=label,full_owner_digest=full,root_digests=roots,tick=int(core.chemistry.tick),
        W_digest=data_sha256(core.spiking_language_loop.w_projector),owner_paths=len(rc),tensor_leaves=sum(r['type']=='tensor'for r in rc),rows=rc)
    with path.open('wb')as out:
        with gzip.GzipFile(fileobj=out,mode='wb',mtime=0,filename='')as f:f.write((json.dumps(result,ensure_ascii=True,separators=(',',':'),allow_nan=False)+'\n').encode())
    print('OWNER INVENTORY',label,full,'paths',len(rc),'tensors',result['tensor_leaves'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--p59',required=True,type=Path);p.add_argument('--out-dir',required=True,type=Path);p.add_argument('--arm',required=True,choices=('stock','capture'));a=p.parse_args()
    a.repo=a.repo.resolve();a.assets=a.assets.resolve();a.out_dir=a.out_dir.resolve();a.p59=a.p59.resolve()
    need(not a.out_dir.exists(),'fresh unique output');a.out_dir.mkdir(parents=True)
    for k,v in P59.items():need(fsha(a.p59/k)==v,'pinned P59 '+k)
    base=a.repo/'experiments/knowledge_core_unification/purple_context_v19'
    for k,v in ((base/'run.py',P19),(a.repo/'ziwago/organism/flat.py',FLAT),(a.repo/'ziwago/organism/trainer_handoff.py',NATIVE_HASH),(a.repo/'tools/probes/native_full_vocab_retention.py',PROBE)):
        need(fsha(k)==v,'exact native source '+str(k.name))
    a.route='context';a.credit='stock';a.seed=2963;a.waves=1;a.eval_each=False;a.recovery=False;a.seconds=1800;a.out=a.out_dir/'result.json'
    sys.path[:0]=[str(base),str(a.p59)]
    from capture import Recorder
    sp=importlib.util.spec_from_file_location('p19',base/'run.py');p19=importlib.util.module_from_spec(sp);sp.loader.exec_module(p19)
    old_scope=p19.ar.PositionScope;old_train=p19.train_wave
    recorder=Recorder(a.out_dir/'teacher.jsonl.gz',a.out_dir/'initial-W.f32')if a.arm=='capture'else None
    class Scope(old_scope):
        @contextlib.contextmanager
        def teacher(self,out,target,position,lesson_id,mod):
            with super().teacher(out,target,position,lesson_id,mod):
                recorder.start(self,out,target)
                yield self
        def result(self,r):
            super().result(r);recorder.finish(self,r)
    def train(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets):
        need(credit.mode=='stock' and wave==1,'fixed stock and single wave')
        snap(core,nr,'pre',a.out_dir/'pre.json.gz')
        old_call=credit.call
        if recorder is not None:
            recorder.bind(credit,nr.digest(core))
            credit.call=lambda W,x,e,gain,**kw:recorder.writer(W,x,e,gain,kw,old_call)
            p19.ar.PositionScope=Scope
        try:
            q=old_train(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets)
        finally:
            credit.call=old_call;p19.ar.PositionScope=old_scope
            if recorder is not None and recorder.current is None:recorder.unbind()
        snap(core,nr,'post',a.out_dir/'post.json.gz')
        return q
    p19.train_wave=train
    try:
        r=p19.run(a)
        if recorder is not None:need(recorder.rows==sum(w['actual']['expected_positions']for w in r['waves']),'complete exact capture')
        a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    finally:
        if recorder is not None:recorder.close()
        p19.train_wave=old_train;p19.ar.PositionScope=old_scope
if __name__=='__main__':main()
