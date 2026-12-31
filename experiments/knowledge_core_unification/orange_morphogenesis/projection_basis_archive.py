"""M381 independent cold restore of an observed source-qualified bipolar basis.
Archive the exact packed coefficients and FIT identity history, not raw text.
Requires a trusted archive digest, expected owner generation, independent FIT
source pins and prior pin; no self-authentication of outside provenance.
"""
from hashlib import sha256
from threading import RLock
import json
from .observed_projection_basis import ObservedProjectionBasis
from .packed_context_projection import PackedBipolarProjection,projection_digest
from .typed_source_journal import canonical
_VERSION='orange.observed-bipolar-basis.v1'
_MAX=64*1024*1024
def _hex(p):return type(p)is str and len(p)==64 and all(c in '0123456789abcdef'for c in p)
def _header(basis,packed):
    return dict(version=_VERSION,policy=list(basis.policy),prior=basis._prior_pin,rows=packed.rows,width=packed.width,dense_pin=packed.dense_pin,source_pins=[list(x)for x in sorted(basis._sources.items())],generation=basis._generation,retired=sorted(basis._retired),blocked=basis._blocked,geometry=basis._geometry,owner=basis._pin)
def seal(basis,*,expected_owner):
    if type(basis)is not ObservedProjectionBasis:raise ValueError('observed basis owner')
    with basis._lock:
        if basis.pin()!=expected_owner:raise ValueError('current basis owner required')
        packed=basis._matrix if type(basis._matrix)is PackedBipolarProjection else PackedBipolarProjection.observe(basis._matrix)
        if not packed.valid():raise ValueError('invalid basis geometry')
        h=canonical(_header(basis,packed));blob=len(h).to_bytes(4,'little')+h+packed.data
        if len(blob)>_MAX:raise ValueError('bounded learned projection archive')
        return blob,sha256(blob).hexdigest()
def restore(blob,*,expected_archive,expected_owner,expected_prior,expected_fit_pins):
    if type(blob)is not bytes or not 4<len(blob)<=_MAX or not _hex(expected_archive)or sha256(blob).hexdigest()!=expected_archive or not _hex(expected_owner)or not _hex(expected_prior):raise ValueError('trusted current basis archive')
    n=int.from_bytes(blob[:4],'little')
    if not 0<n<len(blob)-4:raise ValueError('bounded basis header')
    raw=blob[4:4+n]
    try:d=json.loads(raw)
    except (UnicodeError,json.JSONDecodeError) as e:raise ValueError('invalid basis record')from e
    keys={'version','policy','prior','rows','width','dense_pin','source_pins','generation','retired','blocked','geometry','owner'}
    if type(d)is not dict or set(d)!=keys or canonical(d)!=raw or d['version']!=_VERSION or d['owner']!=expected_owner or d['prior']!=expected_prior:raise ValueError('canonical current basis record')
    p=d['policy'];rows=d['rows'];w=d['width']
    if type(p)is not list or len(p)!=5 or p[0]!='FIT-bipolar-spectral-v1' or type(rows)is not int or type(w)is not int or not 1<=w<rows or w!=p[1] or type(p[1])is not int or type(p[2])is not int or not 1<=p[2]<=8 or type(p[3])is not float or not 0<=p[3]<=16 or type(p[4])is not int:raise ValueError('bounded basis policy')
    src=d['source_pins']
    if type(src)is not list or not src or any(type(x)is not list or len(x)!=2 or type(x[0])is not str or not x[0]or not _hex(x[1])for x in src):raise ValueError('canonical FIT identities')
    sources=dict(src)
    if src!=[list(x)for x in sorted(sources.items())]or type(expected_fit_pins)is not dict or sources!=expected_fit_pins:raise ValueError('independent current FIT history differs')
    generation=d['generation'];retired=d['retired'];blocked=d['blocked']
    if type(generation)is not int or type(blocked)is not bool or generation not in (0,1)or generation!=int(blocked)or type(retired)is not list or len(retired)!=generation or any(type(x)is not str or x not in sources for x in retired):raise ValueError('invalid basis lifecycle')
    packed=PackedBipolarProjection(rows,w,blob[4+n:],d['dense_pin'])
    if not _hex(d['dense_pin'])or not packed.valid():raise ValueError('basis coefficient integrity')
    b=ObservedProjectionBasis.__new__(ObservedProjectionBasis);b._lock=RLock();b._sources=sources;b._retired=set(retired);b._blocked=blocked;b._generation=generation;b._matrix=packed;b._prior_pin=expected_prior;b._policy=tuple(p)
    b._geometry=sha256(repr((b.policy,b._prior_pin,projection_digest(packed),tuple(sorted(sources.items())))).encode()).hexdigest();b._pin=b._make_pin()
    if b._geometry!=d['geometry']or b.pin()!=expected_owner or canonical(_header(b,packed))!=raw:raise ValueError('basis reconstruction differs')
    return b
