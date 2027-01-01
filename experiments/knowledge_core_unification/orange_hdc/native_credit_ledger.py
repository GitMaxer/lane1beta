"""Canonical detached exact archived local-credit code, not a physical state archive."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,struct,math,os,tempfile
import torch
from native_flat_scope import require,t_sha
from local_margin_credit import waterfill
MAGIC=b'ORHDC193'
HEAD=struct.Struct('<8sHHHH')
LHEAD=struct.Struct('<HH32s32s')
RECORD=struct.Struct('<IdddBBH32s32s32s')
D=516;V=50257;F=D*4
MAX_LESSONS=2048;MAX_ROWS=16;MAX_BYTES=MAX_LESSONS*(LHEAD.size+MAX_ROWS*(RECORD.size+F))+HEAD.size+192
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(s):
    require(type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s),'canonical SHA256 digest')
    return bytes.fromhex(s)
@dataclass(frozen=True)
class Record:
    target:int;budget:float;dose:float;alpha:float;rejected:bool;changed:int;feature_sha:str;pre:str;post:str;feature:bytes
@dataclass(frozen=True)
class Lesson:
    phase:int;ordinal:int;sid_sha:str;W_sha:str|None;rows:tuple
@dataclass(frozen=True)
class Ledger:
    source_sha:str;archive_sha:str;initial_sha:str;A_sha:str;B1_sha:str;B3_sha:str;lessons:tuple
def record(c):
    z=c['local'];cert=z['certificate'];f=torch.tensor(z['feature'],dtype=torch.float32)
    require(f.shape==(D,)and t_sha(f)==z['feature_sha'],'original archived feature SHA')
    return Record(z['target_col'],cert['stock_budget'],cert.get('dose',1.),cert['alpha'],cert['rounded_rejected'],z['changed_columns'],z['feature_sha'],z['pre_score_sha'],z['post_score_sha'],f.numpy().astype('<f4',copy=False).tobytes())
def make(data,source_sha,archive_sha,initial_sha):
    require(data['status']=='complete'and data['root_restored']and not data.get('failure'),'completed actual source')
    a=data['B_arms']['source_synaptic_bank'];cross=a['observed_score_crossover'];ls=[]
    for phase,lessons in ((0,data['A_lessons']),(1,[l for l in a['lessons']if l['wave']==1]),(2,[l for l in a['lessons']if l['wave']>1])):
      for l in lessons:
        z=tuple(record(c)for c in l['credit']if c['native_updated'])
        ls.append(Lesson(phase,len(ls),digest(l['sid'].encode()),l.get('bank_write',{}).get('after_W'),z))
    return Ledger(source_sha,archive_sha,initial_sha,a['base_W'],cross['B1_W_pins']['new'],cross['B3_W_pins']['new'],tuple(ls))
def validate_record(r):
    require(type(r.target)is int and 0<=r.target<V and all(math.isfinite(x)for x in (r.budget,r.dose,r.alpha))and r.budget>=0 and 0<=r.dose<=1 and 0<=r.alpha<=1 and type(r.rejected)is bool and type(r.changed)is int and 0<=r.changed<=V and type(r.feature)is bytes and len(r.feature)==F,'bounded canonical credit record')
    for s in (r.feature_sha,r.pre,r.post):sha(s)
    f=torch.frombuffer(bytearray(r.feature),dtype=torch.float32)
    require(bool(torch.isfinite(f).all())and t_sha(f)==r.feature_sha and float(f.double().norm())>0,'exact original finite feature bytes')
    return f
def encode(ledger):
    l=ledger.lessons;require(0<len(l)<=MAX_LESSONS,'bounded ledger lessons')
    counts=[sum(x.phase==k for x in l)for k in range(3)];require(all(counts),'all three archived phases')
    out=bytearray(HEAD.pack(MAGIC,1,*counts))
    for s in (ledger.source_sha,ledger.archive_sha,ledger.initial_sha,ledger.A_sha,ledger.B1_sha,ledger.B3_sha):out.extend(sha(s))
    for i,x in enumerate(l):
      require(x.ordinal==i and x.phase==(0 if i<counts[0]else 1 if i<sum(counts[:2])else 2)and len(x.rows)<=MAX_ROWS and ((x.W_sha is None)==(x.phase==0)),'exact lesson order and source bank W receipt')
      out.extend(LHEAD.pack(x.ordinal,len(x.rows),sha(x.sid_sha),sha(x.W_sha)if x.W_sha else bytes(32)))
      for r in x.rows:
        validate_record(r);out.extend(RECORD.pack(r.target,r.budget,r.dose,r.alpha,int(r.rejected),0,r.changed,sha(r.feature_sha),sha(r.pre),sha(r.post)));out.extend(r.feature)
    return bytes(out)
def decode(raw,expected_sha):
    require(type(raw)is bytes and digest(raw)==expected_sha and 0<len(raw)<=MAX_BYTES,'externally pinned bounded credit ledger')
    require(len(raw)>=HEAD.size+192,'complete header');magic,ver,*counts=HEAD.unpack_from(raw)
    require(magic==MAGIC and ver==1 and all(counts)and sum(counts)<=MAX_LESSONS,'exact ledger schema and lesson counts')
    p=HEAD.size;sh=[]
    for _ in range(6):sh.append(raw[p:p+32].hex());p+=32
    lessons=[]
    for i in range(sum(counts)):
      require(p+LHEAD.size<=len(raw),'complete canonical lesson header');ordinal,n,sid,w=LHEAD.unpack_from(raw,p);p+=LHEAD.size
      phase=0 if i<counts[0]else 1 if i<sum(counts[:2])else 2
      require(ordinal==i and n<=MAX_ROWS and ((w==bytes(32))==(phase==0)),'exact ledger ordinal and phase')
      rr=[]
      for _ in range(n):
        require(p+RECORD.size+F<=len(raw),'complete fixed archived credit record')
        t,b,d,a,reject,reserved,changed,fs,pre,post=RECORD.unpack_from(raw,p);p+=RECORD.size
        require(reserved==0 and reject in(0,1),'canonical reserved and flag');f=raw[p:p+F];p+=F
        r=Record(t,b,d,a,bool(reject),changed,fs.hex(),pre.hex(),post.hex(),f);validate_record(r);rr.append(r)
      lessons.append(Lesson(phase,ordinal,sid.hex(),None if phase==0 else w.hex(),tuple(rr)))
    require(p==len(raw),'no trailing ledger data')
    led=Ledger(*sh,tuple(lessons));require(encode(led)==raw,'exact canonical archive re-encode')
    return led
def load(path,expected_sha):
    p=Path(path);require(p.is_file()and 0<p.stat().st_size<=MAX_BYTES,'bounded credit ledger file')
    with p.open('rb')as f:raw=f.read(MAX_BYTES+1)
    return decode(raw,expected_sha)
def write_new(path,raw):
    path=Path(path);require(type(raw)is bytes and 0<len(raw)<=MAX_BYTES and path.parent.is_dir(),'bounded canonical publication');tmp=None
    try:
      fd,tmp=tempfile.mkstemp(prefix='.credit-',dir=path.parent)
      with os.fdopen(fd,'wb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
      os.link(tmp,path)
      fd=os.open(path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
      try:os.fsync(fd)
      finally:os.close(fd)
    finally:
      if tmp is not None:os.unlink(tmp)
def recover(initial,ledger):
    require(initial.shape==(D,V)and initial.dtype==torch.float32 and initial.device.type=='cpu'and initial.is_contiguous()and t_sha(initial)==ledger.initial_sha,'exact initial W receiver')
    W=initial.clone();A=B1=None;rows=0;lessons=0
    for i,l in enumerate(ledger.lessons):
      for r in l.rows:
        f=validate_record(r);s=f@W;require(t_sha(s)==r.pre,'actual pre-score proof');norm=float(f.double().norm())
        h,_=waterfill(s,r.target,norm,r.budget);h*=r.dose;h*=r.alpha;cols=torch.where(h!=0)[0];old=W[:,cols].clone()
        if len(cols)and not r.rejected:W[:,cols]=(old.double()+f.double()[:,None]/norm*h[cols][None,:]).to(W)
        require(t_sha(f@W)==r.post and int((W[:,cols]!=old).any(0).sum())==r.changed,'actual post score/changed-column proof');rows+=1
      if l.W_sha:require(t_sha(W)==l.W_sha,'actual private lesson W proof')
      lessons+=1;next_phase=ledger.lessons[i+1].phase if i+1<len(ledger.lessons)else None
      if next_phase!=l.phase:
        target=(ledger.A_sha,ledger.B1_sha,ledger.B3_sha)[l.phase];require(t_sha(W)==target,'exact phase terminal W proof')
        if l.phase==0:A=W.clone()
        elif l.phase==1:B1=W.clone()
    require(t_sha(initial)==ledger.initial_sha and A is not None and B1 is not None,'original receiver unchanged')
    return A,B1,W,dict(scored=rows,lessons=lessons)
