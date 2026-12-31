"""M358 bounded durable observed lexical snapshot, strict trusted restore.
Records + lifecycle/version replay history, not cached decoded fields or
native state. Corpus, atlas, composer and caller-supplied encoder identity
must independently match. Archive SHA mandatory because replay history is
not itself committed by the current semantic pin. No external auth claim.
"""
from hashlib import sha256
import json,zlib
from .typed_source_journal import canonical
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord,SensePin
from .lexical_merkle_index import LexicalMerkleIndex,record_leaf,tombstone_leaf
_MAX=64*1024*1024
_VERSION='orange.lexical.snapshot.v1'
def _pin(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)
def _record(r):return [r.synset,r.raw_pin,list(r.members),list(r.gloss_words)]
def _parse(x):
    if type(x)is not list or len(x)!=4 or type(x[2])is not list or type(x[3])is not list:raise ValueError('canonical lexical record')
    r=SenseRecord.observe(x[0],x[1],x[2],x[3])
    if _record(r)!=x:raise ValueError('noncanonical lexical record')
    return r
def export_lexical_archive(owner,*,expected_pin,encoder_pin):
    if type(owner)is not LexicalSenseAuthority or not _pin(encoder_pin):raise ValueError('current lexical and encoder identity')
    with owner._lock,owner.base._lock:
        if not owner.current(expected_pin):raise ValueError('stale lexical generation')
        doc=dict(version=_VERSION,atlas=owner.atlas.pin,context=owner.base.pin(),composer=owner.composer.coordinate_pin,encoder=encoder_pin,lexical=expected_pin.lexical,generation=expected_pin.generation,merkle=owner._merkle is not None,records=[_record(r) for _,r in sorted(owner._records.items())],retired=sorted(owner._retired),versions=[[s,sorted(v)] for s,v in sorted(owner._source_versions.items())])
        raw=canonical(doc)
        if len(raw)>_MAX:raise ValueError('lexical archive budget')
        blob=zlib.compress(raw,6);return blob,sha256(blob).hexdigest()
def restore_lexical_archive(blob,base,composer,atlas,word_encoder,*,expected_archive,expected_owner,expected_encoder):
    if type(blob)is not bytes or len(blob)>_MAX or not _pin(expected_archive) or sha256(blob).hexdigest()!=expected_archive or type(expected_owner)is not SensePin or not _pin(expected_encoder):raise ValueError('trusted lexical archive identity')
    try:
        z=zlib.decompressobj();raw=z.decompress(blob,_MAX+1)
        if len(raw)>_MAX or not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError('bounded lexical archive')
        d=json.loads(raw)
        if type(d)is not dict or set(d)!=set(('version','atlas','context','composer','encoder','lexical','generation','merkle','records','retired','versions')) or canonical(d)!=raw or d['version']!=_VERSION or d['atlas']!=atlas.pin or d['context']!=base.pin() or d['context']!=expected_owner.context or d['composer']!=composer.coordinate_pin or d['encoder']!=expected_encoder or d['lexical']!=expected_owner.lexical or d['generation']!=expected_owner.generation:raise ValueError('lexical receiver identity mismatch')
        if type(d['generation'])is not int or d['generation']<0 or type(d['merkle'])is not bool or type(d['records'])is not list or type(d['retired'])is not list or type(d['versions'])is not list or len(d['records'])+len(d['retired'])>len(atlas.ids):raise ValueError('bounded observed inventory')
        records=[_parse(x) for x in d['records']];rec={r.synset:r for r in records};ret=d['retired']
        if list(rec)!=sorted(rec) or len(rec)!=len(records) or any(type(s)is not str or s not in atlas.index for s in ret) or ret!=sorted(set(ret)) or set(ret)&set(rec) or d['generation']<len(ret):raise ValueError('canonical current and retired records')
        versions={}
        for item in d['versions']:
            if type(item)is not list or len(item)!=2:raise ValueError('canonical lexical version history')
            s,v=item
            if type(s)is not str or s in versions or s not in rec and s not in ret or type(v)is not list or not v or any(type(p)is not str or len(p)!=64 for p in v) or v!=sorted(set(v)) or (s in rec and rec[s].raw_pin not in v):raise ValueError('invalid lexical version history')
            versions[s]=set(v)
        if list(versions)!=sorted(versions) or not set(ret)<=set(versions):raise ValueError('incomplete lexical replay history')
        owner=LexicalSenseAuthority(base,composer,atlas,records,word_encoder,merkle_pin=d['merkle'])
        with owner._lock,base._lock:
            owner._retired=set(ret);owner._source_versions=versions;owner._generation=d['generation']
            if d['merkle']:
                entries=[(atlas.index[s],record_leaf(s,r.digest())) for s,r in rec.items()]+[(atlas.index[s],tombstone_leaf(s)) for s in ret];owner._merkle=LexicalMerkleIndex(len(atlas.ids),entries)
            owner._pin=owner._make_pin()
            if owner._pin!=expected_owner:raise ValueError('reconstructed current lexical pin differs')
        return owner
    except (zlib.error,UnicodeError,TypeError,KeyError,AttributeError) as e:raise ValueError('malformed lexical archive') from e
