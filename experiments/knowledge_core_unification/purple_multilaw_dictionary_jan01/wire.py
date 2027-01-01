"""Transparent deterministic content-addressed dictionary for exact mixed-law wire.
Only exact source metadata/receipt/address and typed per-feature model metadata
are interned. Numeric predictions remain separate per feature. Pure expansion
is not authority; actual current source/M/law recompute is mandatory verification.
"""
from hashlib import sha256
from ..hkb.contract import encode,decode,require,name,integer
from ..purple_multilaw_batch_jan01.exchange import issue as actual_issue,split as legacy_split,MAX_WIRE,VERSION as MIXED
VERSION='purple.multilaw.proof-dictionary.v1'
KINDS=('receipt','address','factual','model');LIMITS={'receipt':4096,'address':192,'factual':64,'model':4}

def digest(kind,raw):return sha256(b'purple.proof-dictionary.v1\0'+kind.encode('ascii')+b'\0'+raw).hexdigest()
def hexsha(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def receipt(x):
    require(type(x)is list and len(x)==5 and hexsha(x[3])and hexsha(x[4]),'typed exact source receipt');name(x[0]);integer(x[1]);name(x[2]);return x

def address(x):
    require(type(x)is list and len(x)==7,'typed source address');integer(x[2]);[name(v)for i,v in enumerate(x)if i!=2];return x

def model(x,f):
    require(type(f)is int and f in (8,17,27,35)and type(x)is dict and set(x)=={'digest','actual_training_scope_proof','family','cal_max','fit_count','cal_count'}and hexsha(x['digest'])and hexsha(x['actual_training_scope_proof'])and type(x['family'])is str and type(x['fit_count'])is int and type(x['cal_count'])is int and type(x['cal_max'])in (float,int),'typed feature model metadata');return [f,x]

class _Intern:
    """Hasher argument only for explicit collision unit test; production pack
    always uses the fixed domain-separated SHA256 implementation."""
    def __init__(self,hasher=digest):self.hasher=hasher;self.tables={k:{}for k in KINDS}
    def add(self,k,x):
        require(k in KINDS,'typed dictionary kind');raw=encode(x);h=self.hasher(k,raw);require(hexsha(h),'dictionary digest')
        old=self.tables[k].get(h)
        if old is not None:require(old[0]==raw,'dictionary hash collision');return h
        require(len(self.tables[k])<LIMITS[k],'dictionary entry cap');self.tables[k][h]=(raw,x);return h
    def maps(self):return {k:{h:i for i,h in enumerate(sorted(t))}for k,t in self.tables.items()}

def _factual(x):
    require(type(x)is dict and set(x)=={'anchor','events','facets','groups','identity','inspected','intervals','pins','query_sha','route','status','version'}and type(x['pins'])is list and hexsha(x['query_sha']),'typed factual source proof');return x

def _raw_rows(d):
    require(type(d)is dict and set(d)=={'type','binding','request_sha','components','results','source_authority','execution_permitted'}and d['type']==MIXED and d['source_authority']is False and d['execution_permitted']is False and hexsha(d['request_sha']),'canonical exact mixed frame')
    require(type(d['results'])is list and 1<=len(d['results'])<=64,'bounded rows');return d['results']

def _row(x):
    require(type(x)is dict and set(x)=={'result','factual','model','blue','yellow'},'exact result row schema');r=x['result'];y=x['yellow'];b=x['blue']
    require(type(r)is dict and set(r)=={'status','feature','weights','level','source_pins','model_proof','cal_residual','alpha','execution_permitted'}and type(r['feature'])is int and r['feature']in (8,17,27,35)and r['execution_permitted']is False and type(r['source_pins'])is list,'typed result')
    require(type(y)is dict and set(y)=={'status','typed_target','prefix_proofs','token_id','logit','physical_state','source_authority','execution_permitted'}and y['source_authority']is False and y['execution_permitted']is False and type(y['prefix_proofs'])is list and len(y['prefix_proofs'])<=2,'typed yellow proof')
    require(type(b)is dict and set(b)=={'origin','weights','ordinal','feature','source_authority','execution_permitted'}and b['feature']==r['feature']and b['source_authority']is False and b['execution_permitted']is False,'typed blue proof');return r,y,b

def pack(raw):
    require(type(raw)is bytes and 0<len(raw)<=MAX_WIRE,'bounded exact mixed frame');legacy_split(raw);d=decode(raw,MAX_WIRE);rows=_raw_rows(d);it=_Intern();refs=[]
    for x in rows:
        r,y,b=_row(x);f=_factual(x['factual']);pr=tuple(it.add('receipt',receipt(p))for p in r['source_pins']);fp=tuple(it.add('receipt',receipt(p))for p in f['pins']);fh=it.add('factual',f);kh=it.add('address',address(y['typed_target']));prefix=[]
        for p in y['prefix_proofs']:
            require(type(p)is list and len(p)==2 and type(p[1])is list,'typed prefix proof');prefix.append((it.add('address',address(p[0])),tuple(it.add('receipt',receipt(z))for z in p[1])))
        mh=None if x['model']is None else it.add('model',model(x['model'],r['feature']));refs.append((pr,fp,fh,kh,prefix,mh))
    ix=it.maps();tables={k:[]for k in KINDS}
    for k in KINDS:
        for h,(_,v)in sorted(it.tables[k].items()):
            if k=='factual':v=dict(v,pins=[ix['receipt'][digest('receipt',encode(p))]for p in v['pins']])
            tables[k].append([h,v])
    out=[]
    for x,(pr,fp,fh,kh,prefix,mh)in zip(rows,refs,strict=True):
        r=dict(x['result'],source_pins=[ix['receipt'][h]for h in pr]);y=dict(x['yellow'],typed_target=ix['address'][kh],prefix_proofs=[[ix['address'][k],[ix['receipt'][h]for h in ps]]for k,ps in prefix]);out.append(dict(result=r,factual=ix['factual'][fh],model=None if mh is None else ix['model'][mh],blue=x['blue'],yellow=y))
    result=encode(dict(type=VERSION,original_sha=sha256(raw).hexdigest(),original_bytes=len(raw),binding=d['binding'],request_sha=d['request_sha'],components=d['components'],tables=tables,rows=out,source_authority=False,execution_permitted=False));require(len(result)<=MAX_WIRE,'dictionary wire cap');return result

def unpack(raw):
    require(type(raw)is bytes and 0<len(raw)<=MAX_WIRE,'bounded dictionary wire');d=decode(raw,MAX_WIRE);require(type(d)is dict and encode(d)==raw and set(d)=={'type','original_sha','original_bytes','binding','request_sha','components','tables','rows','source_authority','execution_permitted'}and d['type']==VERSION and d['source_authority']is False and d['execution_permitted']is False and hexsha(d['original_sha'])and type(d['original_bytes'])is int and 0<d['original_bytes']<=MAX_WIRE and hexsha(d['request_sha']),'canonical dictionary schema')
    ts=d['tables'];require(type(ts)is dict and set(ts)==set(KINDS)and all(type(ts[k])is list and len(ts[k])<=LIMITS[k]for k in KINDS),'bounded dictionary tables');tables={k:[]for k in KINDS};lengths={k:[]for k in KINDS};used={k:set()for k in KINDS};factual_pins={};factual_total=0;limit=d['original_bytes']
    def get(k,i,mark=True):
        require(type(i)is int and 0<=i<len(tables[k]),'typed bounded dictionary reference')
        if mark:used[k].add(i)
        return tables[k][i]
    def refs(x,mark=True):
        require(type(x)is list and len(x)<=4096,'bounded receipt references');return [get('receipt',i,mark)for i in x]
    def lens(k,i):
        get(k,i,False);return lengths[k][i]
    def body_len(xs):return sum(xs)+max(0,len(xs)-1)
    def pins_len(xs):
        require(type(xs)is list and len(xs)<=4096,'bounded receipt references');return 2+body_len([lens('receipt',i)for i in xs])
    for k in KINDS:
        prior=''
        for i,e in enumerate(ts[k]):
            require(type(e)is list and len(e)==2 and hexsha(e[0])and e[0]>prior,'canonical unique dictionary digest order');h,v=e;prior=h
            if k=='receipt':v=receipt(v)
            elif k=='address':v=address(v)
            elif k=='factual':
                f=_factual(v);factual_pins[i]=tuple(f['pins']);projected=len(encode(dict(f,pins=[])))+pins_len(f['pins'])-2;factual_total+=projected;require(projected<=limit and factual_total<=limit,'expanded factual proof budget');v=dict(f,pins=refs(f['pins'],False))
            else:require(type(v)is list and len(v)==2,'typed feature model entry');v=model(v[1],v[0])
            vr=encode(v);require(len(vr)<=limit and digest(k,vr)==h,'dictionary digest/collision mismatch');tables[k].append(v);lengths[k].append(len(vr))
    rows=d['rows'];require(type(rows)is list and 1<=len(rows)<=64,'bounded dictionary rows');out=[];header=dict(type=MIXED,binding=d['binding'],request_sha=d['request_sha'],components=d['components'],results=[],source_authority=False,execution_permitted=False);projected_total=len(encode(header));require(projected_total<=limit,'expanded header budget')
    for x in rows:
        r,y,b=_row(x);fp=get('factual',x['factual']);fi=x['factual'];used['receipt'].update(factual_pins[fi]);r0=dict(r,source_pins=[]);y0=dict(y,typed_target=None,prefix_proofs=[]);base_len=len(encode(dict(result=r0,factual=None,model=None,blue=b,yellow=y0)));prefix_lengths=[]
        for p in y['prefix_proofs']:
            require(type(p)is list and len(p)==2,'typed prefix references');prefix_lengths.append(lens('address',p[0])+pins_len(p[1])+3)
        ml=0 if x['model']is None else len(encode(get('model',x['model'],False)[1]))-4
        projected=base_len+lengths['factual'][fi]-4+ml+lens('address',y['typed_target'])-4+pins_len(r['source_pins'])-2+body_len(prefix_lengths)
        projected_total+=projected+int(bool(out));require(projected_total<=limit,'expanded row budget');rr=dict(r,source_pins=refs(r['source_pins']));target=get('address',y['typed_target']);prefix=[]
        for p in y['prefix_proofs']:
            require(type(p)is list and len(p)==2,'typed prefix references');prefix.append([get('address',p[0]),refs(p[1])])
        mm=None
        if x['model']is not None:
            f,mm=get('model',x['model']);require(f==r['feature'],'foreign feature model proof')
        yy=dict(y,typed_target=target,prefix_proofs=prefix);out.append(dict(result=rr,factual=fp,model=mm,blue=b,yellow=yy))
    require(projected_total==limit and all(used[k]==set(range(len(tables[k])))for k in KINDS),'expanded length or unused/hidden dictionary entry')
    result=encode(dict(type=MIXED,binding=d['binding'],request_sha=d['request_sha'],components=d['components'],results=out,source_authority=False,execution_permitted=False));require(len(result)==d['original_bytes']and sha256(result).hexdigest()==d['original_sha'],'exact expanded wire digest/length');legacy_split(result);return result

def issue(cache,laws,queries):
    raw,st=actual_issue(cache,laws,queries);packed=pack(raw);return packed,dict(original_bytes=len(raw),dictionary_bytes=len(packed),**st)

def verify(packed,cache,laws,queries):
    try:
        raw=unpack(packed);actual,_=actual_issue(cache,laws,queries);return raw==actual and packed==pack(actual)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError,RecursionError):return False

def split(packed):return legacy_split(unpack(packed))
