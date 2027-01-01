"""Audit exact native owner tree coverage; never normalize or waive strict digest."""
import argparse,collections,datetime,gzip,hashlib,json,sys
from pathlib import Path
from run import fsha,need

def load(p):
    with gzip.open(p,'rt')as f:return json.load(f)
def index(rows):
    out={}
    for r in rows:
        k=json.dumps(r['path'],separators=(',',':'),ensure_ascii=True)
        need(k not in out,'unique exact typed owner-tree path')
        out[k]=r
    return out
def pathkey(r):
    # Inventory preorder: sorted native key digest, numeric sequence index.
    return tuple((0,x)if type(x)is int else(1,x[0])for x in r['path'])
def stream(p):
    """Bounded-memory parser for the exact run.py JSON manifest layout."""
    f=gzip.open(p,'rt');buf=f.read(1048576);marker=',"rows":['
    while marker not in buf:
        more=f.read(1048576);need(bool(more),'manifest header missing');buf+=more
    h,buf=buf.split(marker,1);header=json.loads(h+'}')
    def rows():
        nonlocal buf
        dec=json.JSONDecoder();pos=0;last=None
        try:
            while True:
                if len(buf)-pos<8:
                    buf=buf[pos:]+f.read(1048576);pos=0
                need(pos<len(buf),'unterminated manifest')
                if buf[pos]==']':
                    need((buf[pos+1:]+f.read()).strip()=='}','exact manifest terminal')
                    break
                while True:
                    try:r,end=dec.raw_decode(buf,pos);break
                    except json.JSONDecodeError:
                        buf=buf[pos:];pos=0;more=f.read(1048576);need(bool(more),'truncated row');buf+=more
                k=pathkey(r);need(last is None or k>last,'strict unique manifest path preorder');last=k
                yield r
                pos=end
                if pos==len(buf):
                    buf=f.read(1048576);pos=0
                need(pos<len(buf)and buf[pos]in ',]','exact row separator')
                if buf[pos]==',':pos+=1
                if pos>1048576:buf=buf[pos:]+f.read(1048576);pos=0
        finally:f.close()
    return header,rows()
def compare_streams(a,b,ar,br):
    need(a['label']==b['label'],'matched owner checkpoint')
    ai=iter(ar);bi=iter(br);ra=next(ai,None);rb=next(bi,None);mismatch=[];counts=[0,0];tensors=[0,0];matched=0
    per_component={}
    def component(r):
        return '/'.join(x[1]if isinstance(x,list)else str(x)for x in r['path'][:2])
    def consume(a,b):
        nonlocal matched
        qa=a or b;key=component(qa)
        row=per_component.setdefault(key,dict(stock=0,capture=0,matched=0,tensor_stock=0,tensor_capture=0,tensor_matched=0))
        for i,x in enumerate((a,b)):
            if x is not None:
                counts[i]+=1;row[('stock','capture')[i]]+=1
                if x['type']=='tensor':tensors[i]+=1;row[('tensor_stock','tensor_capture')[i]]+=1
        if a==b:
            matched+=1;row['matched']+=1
            if a['type']=='tensor':row['tensor_matched']+=1
        else:
            kind='missing' if a is None or b is None else 'tensor'if 'tensor'in (a['type'],b['type'])else 'value_or_structure'
            mismatch.append(dict(path=qa['path'],kind=kind,stock=a,capture=b))
    while ra is not None or rb is not None:
        if ra is None or (rb is not None and pathkey(rb)<pathkey(ra)):
            consume(None,rb);rb=next(bi,None)
        elif rb is None or pathkey(ra)<pathkey(rb):
            consume(ra,None);ra=next(ai,None)
        else:
            consume(ra,rb);ra=next(ai,None);rb=next(bi,None)
    need(counts==[a['owner_paths'],b['owner_paths']],'full inventory path counts')
    need(tensors==[a['tensor_leaves'],b['tensor_leaves']],'full tensor inventory counts')
    rootdiff=[k for k in sorted(a['root_digests'].keys()|b['root_digests'].keys())if a['root_digests'].get(k)!=b['root_digests'].get(k)]
    full=a['full_owner_digest']==b['full_owner_digest']
    need(full==(not mismatch),'native strict digest agrees with complete tree comparison')
    def utc_literal(r):
        if not r or 'iso_literal' not in r:return False
        try:
            t=datetime.datetime.fromisoformat(r['iso_literal'])
            return t.tzinfo is not None and t.utcoffset()==datetime.timedelta(0)
        except ValueError:return False
    ranks=collections.Counter()
    for r in mismatch:
        path=r['path'];last=path[-1]if path else None
        timestamp=bool(utc_literal(r['stock'])and utc_literal(r['capture'])and isinstance(last,list)and last[1]=="'observed_at'")
        r['exact_observed_at_value']=timestamp
        ranks['observed_at'if timestamp else r['kind']]+=1
    return dict(label=a['label'],stock_digest=a['full_owner_digest'],capture_digest=b['full_owner_digest'],strict_owner_parity=full,
        component_counts=per_component,matching_paths=matched,stock_paths=counts[0],capture_paths=counts[1],root_differences=rootdiff,
        tensor_leaves_stock=tensors[0],tensor_leaves_capture=tensors[1],tensor_mismatch=sum(r['kind']=='tensor'for r in mismatch),
        mismatches=mismatch,mismatch_counts=dict(ranks),stock_roots=a['root_digests'],capture_roots=b['root_digests'],
        W_digest_stock=a['W_digest'],W_digest_capture=b['W_digest'],W_equal=a['W_digest']==b['W_digest'],ticks=[a['tick'],b['tick']],
        exact_observed_at_only=bool(mismatch and set(ranks)=={'observed_at'}))
def compare(a,b):
    return compare_streams(a,b,a['rows'],b['rows'])
def compare_files(a,b):
    ah,ar=stream(a);bh,br=stream(b)
    return compare_streams(ah,bh,ar,br)
def owner_rows(run,tag):return {q['owner']for q in run['panels'][tag]}
def audit(raw,p59):
    from run import P59
    for f,h in P59.items():need(fsha(p59/f)==h,'exact P59 source')
    sys.path.insert(0,str(p59));from audit import audit as validate
    stock=raw/'stock';capture=raw/'capture'
    sv=json.loads((stock/'result.json').read_text());cv=json.loads((capture/'result.json').read_text())
    pre=compare_files(stock/'pre.json.gz',capture/'pre.json.gz');post=compare_files(stock/'post.json.gz',capture/'post.json.gz')
    for run,key in ((sv,'stock'),(cv,'capture')):
        need(run['pristine']==pre[key+'_digest'] and pre['ticks']==[0,0],'exact prior owner from actual baseline')
        need(owner_rows(run,'A1')==owner_rows(run,'negative')=={post[key+'_digest']},'captured trained owner before free evaluation exactly identical to original owner repeated after restoration')
    teacher=validate(capture/'teacher.jsonl.gz',capture/'initial-W.f32',stock/'result.json',capture/'result.json')
    need(fsha(p59/'AUDIT.json')=='1ddff5e0d7129a7013f45533c5639152f88b4844960431964f27da05ae63f800','exact sealed historical P59 audit')
    old=json.loads((p59/'AUDIT.json').read_text());need(teacher['initial_W_sha']==old['initial_W_sha']and teacher['final_W_sha']==old['final_W_sha']and teacher['teacher_rows']==old['teacher_rows'],'actual original P59 exact native complete teacher hashes/features/read/errors/winner/dose')
    need(teacher['strict_owner_parity']==post['strict_owner_parity'],'actual strict gate same as independent native P59 audit')
    manifest={}
    for d in (stock,capture):
        for f in sorted(d.iterdir()):
            if f.is_file():manifest[str(f.relative_to(raw))]=dict(size=f.stat().st_size,sha256=fsha(f))
    return dict(arm_scope='Same seed2963, context route, stock writer, 1 wave; detached snapshot inventory on both arms; only P59 capture toggled.',
        pre=pre,post=post,strict_owner_pass=post['strict_owner_parity'],
        original_P59_teacher_hashes_exact=True,
        teacher={k:v for k,v in teacher.items()if k not in ('teacher_rows','owner_mismatches')},
        original_P59_strict_gate=old['strict_gate'],strict_result='PASS'if post['strict_owner_parity'] else 'FAIL_OWNER_PARITY_DO_NOT_PROMOTE',archive=manifest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--p59',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--strict',action='store_true');a=p.parse_args()
    import torch;torch.set_num_threads(1);torch.set_num_interop_threads(1)
    o=audit(a.raw,a.p59);a.out.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
    if a.strict and not o['strict_owner_pass']:sys.exit(2)
