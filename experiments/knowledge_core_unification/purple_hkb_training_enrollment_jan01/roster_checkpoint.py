"""Lossless shared exact membership codec for optional branch checkpoints.
One canonical union of event IDs + independent bitmap per enrollment.
No approximation, no hash truncation, no duplicated source or numeric M.
The wrapper is storage only; unpack then run actual independent source proof.
"""
import base64,binascii
from ..hkb.contract import encode,decode,keys,require
from ..purple_hkb_checkpoint_jan01.checkpoint import digest,hexsha,LIMIT
from .packed import HexSet
VERSION='purple.hkb.exact-roster-transport.v1';MAX_MEMBERS=4096;MAX_UNION=8192;BOUND=LIMIT+(2<<20)

def b64(x):return base64.b64encode(x).decode('ascii')
def un64(x,limit):
    require(type(x)is str and len(x)<=4*((limit+2)//3),'bounded canonical base64')
    try:z=base64.b64decode(x,validate=True)
    except (binascii.Error,ValueError)as exc:raise ValueError('malformed exact roster bytes')from exc
    require(len(z)<=limit and b64(z)==x,'noncanonical roster bytes');return z

def members(raw):
    require(type(raw)is str and 0<len(raw)<=64*MAX_MEMBERS and len(raw)%64==0,'bounded exact hex roster')
    h=HexSet(bytes.fromhex(raw));v=h.tuple();require(HexSet.make(v).raw.hex()==raw,'canonical sorted unique exact roster');return v

def roster_pack(raws):
    require(type(raws)is tuple and 1<=len(raws)<=8,'bounded number of separately enrolled operators');groups=tuple(members(r)for r in raws);u=tuple(sorted(set().union(*map(set,groups))))
    require(len(u)<=MAX_UNION,'bounded exact union');idx={x:i for i,x in enumerate(u)};planes=[]
    for group in groups:
        m=bytearray((len(u)+7)//8)
        for x in group:i=idx[x];m[i//8]|=1<<(i%8)
        planes.append(b64(bytes(m)))
    return dict(union=b64(HexSet.make(u).raw),planes=planes,counts=[len(x)for x in groups])

def roster_unpack(v):
    keys(v,'union planes counts');u=un64(v['union'],32*MAX_UNION);require(len(u)%32==0 and 0<len(u),'exact union ID alignment');xs=HexSet(u).tuple();require(HexSet.make(xs).raw==u,'unique sorted canonical union')
    n=len(xs);planes=v['planes'];counts=v['counts'];require(type(planes)is list and type(counts)is list and 1<=len(planes)==len(counts)<=8,'bounded planes')
    seen=bytearray((n+7)//8);out=[]
    for p,c in zip(planes,counts,strict=True):
        require(type(c)is int and 0<c<=MAX_MEMBERS,'exact membership count');m=un64(p,len(seen));require(len(m)==len(seen)and (n%8==0 or m[-1]>>(n%8)==0),'bitmap size/high-tail bits')
        x=tuple(v for i,v in enumerate(xs)if m[i//8]&(1<<(i%8)));require(len(x)==c,'membership count mismatch')
        for i,b in enumerate(m):seen[i]|=b
        out.append(HexSet.make(x).raw.hex())
    require(sum(int(b).bit_count()for b in seen)==n,'unreferenced union identity')
    require(roster_pack(tuple(out))==v,'noncanonical exact roster codec');return tuple(out)

def pack(raw,*,expected_sha256):
    require(type(raw)is bytes and 0<len(raw)<=BOUND and hexsha(expected_sha256)and digest(raw)==expected_sha256,'trusted inner checkpoint pin')
    v=decode(raw,BOUND);require(type(v)is dict and v.get('version')in ('purple.hkb-branch-checkpoint.v1','purple.hkb-typed-branched-multiview-checkpoint.v1') and encode(v)==raw,'exact supported checkpoint format')
    o,n=v['old'],v['new'];rosters=roster_pack((o['members'],n['members']));payload=v|dict(old={k:x for k,x in o.items()if k!='members'},new={k:x for k,x in n.items()if k!='members'})
    out=encode(dict(version=VERSION,inner_sha=expected_sha256,payload=payload,rosters=rosters));require(len(out)<=BOUND,'bounded transport');return out

def unpack(raw,*,expected_sha256):
    require(type(raw)is bytes and 0<len(raw)<=BOUND and hexsha(expected_sha256)and digest(raw)==expected_sha256,'trusted transport version pin')
    v=decode(raw,BOUND);keys(v,'version inner_sha payload rosters');require(v['version']==VERSION and hexsha(v['inner_sha'])and encode(v)==raw,'canonical exact transport')
    a,b=roster_unpack(v['rosters']);p=v['payload'];require(type(p)is dict and p.get('version')in ('purple.hkb-branch-checkpoint.v1','purple.hkb-typed-branched-multiview-checkpoint.v1') and 'members'not in p['old']and 'members'not in p['new'],'exact supported payload')
    inner=encode(p|dict(old=p['old']|{'members':a},new=p['new']|{'members':b}));require(len(inner)<=BOUND and digest(inner)==v['inner_sha'],'exact complete reconstructed checkpoint')
    require(pack(inner,expected_sha256=v['inner_sha'])==raw,'canonical complete transport');return inner,v['inner_sha']
