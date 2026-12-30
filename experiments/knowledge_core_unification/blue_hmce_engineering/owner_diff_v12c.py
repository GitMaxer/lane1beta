"""Fieldwise exact owner export fingerprint; no broad normalization.
Raw owner SHA remains canonical runtime data_sha256 (separate).
"""
from __future__ import annotations
import base64,hashlib,json,math,struct
from typed_geometry import require,sha,canon
def path_token(k):
    # Typed unambiguous dict key; repr only display metadata.
    if type(k)is str:return ['str',k]
    if type(k)is int:return ['int',str(k)]
    if type(k)is bool:return ['bool',str(k)]
    if k is None:return ['none','']
    if type(k)is float:return ['float64',struct.pack('>d',k).hex()]
    if type(k)is bytes:return ['bytes',base64.b64encode(k).decode()]
    if type(k)is tuple:return ['tuple',[path_token(v)for v in k]]
    raise TypeError('unexpected runtime dict key type '+type(k).__name__)
def typed_path(path):return json.dumps(path,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def display(path):
    return [p[1]if p[0]=='str'else int(p[1])if p[0]in ('index','int')else p for p in path]
def snapshot_fields(snapshot,digest):
    """Fingerprint every data-only leaf and container. No live tensor refs retained.
    Container hash uses typed keys and child leaf hashes; separately preserve exact
    native whole-tree digest. Tensor aliases do not change bytes; native exported
    object IDs/reference leaves are compared as ordinary typed data.
    """
    import torch
    cache={};rows={}
    def visit(x,path):
        key=typed_path(path)
        if isinstance(x,dict):
            sub=[(path_token(k),visit(v,path+[path_token(k)]))for k,v in x.items()]
            ordered=sorted(sub,key=lambda z:canon(z[0]))
            r=dict(kind='dict',n=len(sub),sha=sha(canon(['dict',ordered])))
        elif type(x)in (list,tuple):
            sub=[visit(v,path+[['index',str(i)]])for i,v in enumerate(x)]
            r=dict(kind=type(x).__name__,n=len(sub),sha=sha(canon([type(x).__name__,sub])))
        elif isinstance(x,torch.Tensor):
            # Native digest includes dtype/shape and exact dense bytes; same
            # tensor object in this immutable export can reuse its digest.
            token=id(x)
            h=cache.get(token)
            if h is None:h=digest(x);cache[token]=h
            r=dict(kind='tensor',dtype=str(x.dtype),shape=list(x.shape),sha=h)
        else:
            h=digest(x)
            r=dict(kind=type(x).__name__,sha=h)
            if x is None or type(x)in (bool,int):r['value']=x
            elif type(x)is float:
                r['bits']=struct.pack('>d',x).hex()
                if math.isfinite(x):r['value']=x
            elif isinstance(x,str):
                # Full short metadata, long strings hash + length.
                if len(x)<=512:r['value']=x
                else:r['len']=len(x)
            elif isinstance(x,bytes):
                if len(x)<=64:r['b64']=base64.b64encode(x).decode()
                else:r['len']=len(x)
        rows[key]=r;return r['sha']
    root=visit(snapshot,[])
    return dict(raw_owner=digest(snapshot),field_merkle=root,n=len(rows),fields=rows)

def diff_fields(a,b,allowed_timestamp_paths):
    """Keep raw differences (incl normalized timestamp) and exact non-time leaves.
    Differing container ancestry is retained separately, not misclassified as
    state mutation when only its reviewed timestamp child changed.
    """
    aa,bb=a['fields'],b['fields'];allowed={typed_path([['index',str(x)]if type(x)is int else['str',x]for x in p])for p in allowed_timestamp_paths}
    raw=[];containers=[];non_time=[];timestamp=[]
    for p in sorted(set(aa)|set(bb)):
        x=aa.get(p);y=bb.get(p)
        if x==y:continue
        row=dict(path=display(json.loads(p)),typed_path=json.loads(p),a=x,b=y)
        if x is not None and y is not None and x['kind'] in ('dict','list','tuple')and y['kind']==x['kind']and x.get('n')==y.get('n'):
            containers.append(row);continue
        raw.append(row)
        if p in allowed and x is not None and y is not None and x['kind']==y['kind']=='str':timestamp.append(row)
        else:non_time.append(row)
    return dict(raw_leaf_or_shape_differences=raw,reviewed_timestamp_differences=timestamp,non_timestamp_differences=non_time,
                changed_container_ancestors=containers,exact_non_timestamp_fields=not non_time)
