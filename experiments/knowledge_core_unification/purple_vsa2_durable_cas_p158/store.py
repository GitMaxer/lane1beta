"""Local Linux durable CAS research store. Trusted directory; no distributed claims."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import fcntl,json,os,tempfile
from ..purple_vsa2_snapshot_wire_p156.wire import dump,restore,canon,MAX
from ..purple_vsa2_operation_receipts_p153.transaction import transact
from ..purple_vsa2_context_sense_p124.sense import _sha

class Store:
    def __init__(self,root,grammar):
        self.root=Path(root);self.root.mkdir(mode=0o700,parents=True,exist_ok=True);self.grammar=grammar
    @contextmanager
    def lock(self):
        with open(self.root/'lock','a+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(f,fcntl.LOCK_UN)
    def syncdir(self):
        fd=os.open(self.root,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    def atomic(self,path,data):
        fd,name=tempfile.mkstemp(prefix='.pending-',dir=self.root)
        try:
            with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            os.replace(name,path);self.syncdir()
        finally:
            if os.path.exists(name):os.unlink(name)
    def head(self):
        raw=(self.root/'head.json').read_bytes();o=json.loads(raw)
        if set(o)!= {'snapshot','blob'} or canon(o)!=raw:raise ValueError('head manifest')
        _sha(o['snapshot']);_sha(o['blob']);return o
    def pinned(self,h):
        p=self.root/('blob-'+h['blob']+'.json')
        if p.stat().st_size>MAX:raise ValueError('blob bounds')
        return restore(p.read_bytes(),self.grammar,expected_blob=h['blob'],expected_snapshot=h['snapshot'])
    def persist(self,X):
        blob=dump(X);h=sha256(blob).hexdigest();p=self.root/('blob-'+h+'.json')
        if p.exists():
            if p.stat().st_size!=len(blob) or p.read_bytes()!=blob:raise ValueError('immutable blob collision')
        else:self.atomic(p,blob)
        return {'snapshot':X.pin,'blob':h}
    def initialize(self,X):
        with self.lock():
            if (self.root/'head.json').exists():raise ValueError('already initialized')
            if X.plan.grammar.digest!=self.grammar.digest:raise ValueError('owner grammar')
            self.atomic(self.root/'head.json',canon(self.persist(X)))
    def current(self,*,expected_current):
        with self.lock():
            h=self.head()
            if h['snapshot']!=expected_current:raise ValueError('stale current')
            return self.pinned(h)
    def commit(self,operations,*,expected_current,fail_after_blob=False):
        with self.lock():
            h=self.head()
            if h['snapshot']!=expected_current:raise ValueError('stale CAS')
            X=self.pinned(h);Y=transact(X,operations,expected_current=expected_current);target=self.persist(Y)
            if fail_after_blob:raise RuntimeError('injected pre-head failure')
            self.atomic(self.root/'head.json',canon(target));return Y
