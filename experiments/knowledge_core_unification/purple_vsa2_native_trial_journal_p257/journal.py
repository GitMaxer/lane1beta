"""Atomic local receipts for long independent native trial arms.

Resume only after reproducing exact initial runtime+RNG and code identity.
Raw tensors never persist here. A missing or invalid journal is not a result.
"""
import json,os,tempfile
from hashlib import sha256
from pathlib import Path

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

class Journal:
    def __init__(self,path,meta,arms):
        self.path=Path(path);self.meta=json.loads(canonical(meta));self.order=tuple(arms);self.results={}
        if len(set(self.order))!=len(self.order) or not self.order:raise ValueError('invalid arm order')
        if self.path.exists():
            x=json.loads(self.path.read_text());body=x['body']
            if sha256(canonical(body)).hexdigest()!=x['sha256'] or body['meta']!=self.meta or tuple(body['order'])!=self.order:
                raise ValueError('journal baseline/code identity mismatch')
            self.results=body['arms']
            if set(self.results)!=set(self.order[:len(self.results)]):raise ValueError('journal incomplete arm order')
    def has(self,arm):return arm in self.results
    def get(self,arm):return self.results[arm]
    def save(self,arm,result):
        if arm in self.results or arm!=self.order[len(self.results)]:raise ValueError('nonsequential arm receipt')
        result=json.loads(canonical(result));body=dict(meta=self.meta,order=list(self.order),arms={**self.results,arm:result})
        record=dict(body=body,sha256=sha256(canonical(body)).hexdigest())
        fd,name=tempfile.mkstemp(prefix=self.path.name+'.',dir=self.path.parent)
        try:
            with os.fdopen(fd,'wb') as f:f.write(canonical(record));f.flush();os.fsync(f.fileno())
            os.replace(name,self.path)
        finally:
            if os.path.exists(name):os.unlink(name)
        self.results[arm]=result

def identity(script,seed,pin,tr,nr,rr,dependencies):
    script=Path(script);root=script.parent.parent
    files=[script]
    for name in dependencies:files.extend(sorted((root/name).glob('*.py')))
    files.append(Path(__file__))
    h=sha256()
    for f in sorted(set(files)):h.update(f.name.encode());h.update(sha256(f.read_bytes()).digest())
    rng=sha256(tr.detach().cpu().contiguous().numpy().tobytes()+nr[1].tobytes()+repr((nr[0],nr[2:],rr)).encode()).hexdigest()
    return dict(seed=seed,pin=pin,rng=rng,code=h.hexdigest(),runtime='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71')
