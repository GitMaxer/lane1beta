"""M358 coherent detached M bundle: corpus + typed journal + lexical snapshot.
All three owner generations sealed under one lock order and external
geometry identities. Restore into new owners, never partial publication
to a running organism. No native weights/state or encoder implementation.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,os,tempfile
from pathlib import Path
from .corpus_context_bank import ContextBank
from .context_composer import ContextComposer
from .corpus_source_archive import export_source_archive,restore_source_archive
from .typed_source_journal import TypedSourceJournal,canonical
from .lexical_source_archive import export_lexical_archive,restore_lexical_archive
from .lexical_sense_authority import LexicalSenseAuthority,SensePin
from .typed_semantic_microzone import RelationAtlas
_MAGIC=b'ORANGE-KNOWLEDGE-BUNDLE-1\0'
_MAX=256*1024*1024
_HEADER=16*1024
@dataclass(frozen=True)
class BundleReceipt:
    archive:str
    corpus_pin:str
    typed_pin:str
    lexical_pin:SensePin
    atlas_pin:str
    composer_pin:str
    encoder_pin:str
@dataclass(frozen=True)
class BundleOwners:
    corpus:ContextBank
    composer:ContextComposer
    typed:TypedSourceJournal
    lexical:LexicalSenseAuthority
def seal_bundle(corpus,typed,lexical,*,expected_corpus,expected_typed,expected_lexical,encoder_pin):
    if type(corpus)is not ContextBank or type(typed)is not TypedSourceJournal or type(lexical)is not LexicalSenseAuthority or lexical.base is not corpus or lexical.atlas.pin!=typed.owner.atlas.pin:raise ValueError('coherent current knowledge owners')
    with lexical._lock,corpus._lock,typed._lock,typed.owner._lock:
        if corpus.pin()!=expected_corpus or not lexical.current(expected_lexical) or typed.owner.pin()!=expected_typed:raise ValueError('stale bundle generation')
        b0,h0=export_source_archive(corpus,expected_pin=expected_corpus);b1=typed.seal(expected_pin=expected_typed);h1=sha256(b1).hexdigest();b2,h2=export_lexical_archive(lexical,expected_pin=expected_lexical,encoder_pin=encoder_pin);c=lexical.composer
        meta=dict(version=1,corpus=expected_corpus,typed=expected_typed,lexical=dict(context=expected_lexical.context,lexical=expected_lexical.lexical,generation=expected_lexical.generation),atlas=lexical.atlas.pin,composer=c.coordinate_pin,encoder=encoder_pin,composer_config=dict(width=c.width,block_size=c.block_size,prepared=c.prepared),parts=[[len(b0),h0],[len(b1),h1],[len(b2),h2]])
        hdr=canonical(meta)
        if len(hdr)>_HEADER or len(hdr)+sum(len(x) for x in (b0,b1,b2))+len(_MAGIC)+4>_MAX:raise ValueError('bounded knowledge bundle')
        blob=_MAGIC+len(hdr).to_bytes(4,'big')+hdr+b0+b1+b2
        return blob,BundleReceipt(sha256(blob).hexdigest(),expected_corpus,expected_typed,expected_lexical,lexical.atlas.pin,c.coordinate_pin,encoder_pin)
def write_new_bundle(path,blob,receipt):
    if type(receipt)is not BundleReceipt or type(blob)is not bytes or sha256(blob).hexdigest()!=receipt.archive:raise ValueError('trusted sealed bundle required')
    p=Path(path);fd,tmp=tempfile.mkstemp(prefix='.'+p.name+'.',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
        os.link(tmp,p);dfd=os.open(p.parent,os.O_RDONLY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
    finally:os.unlink(tmp)
def restore_bundle(blob,keys,projection,context_weights,atlas,word_encoder,*,expected,encoder_pin):
    if type(blob)is not bytes or len(blob)>_MAX or type(expected)is not BundleReceipt or type(atlas)is not RelationAtlas or atlas.pin!=expected.atlas_pin or encoder_pin!=expected.encoder_pin or sha256(blob).hexdigest()!=expected.archive or not blob.startswith(_MAGIC):raise ValueError('trusted bundle identity required')
    i=len(_MAGIC);n=int.from_bytes(blob[i:i+4],'big')
    if not 0<n<=_HEADER or i+4+n>len(blob):raise ValueError('bounded bundle header')
    raw=blob[i+4:i+4+n]
    try:
        m=json.loads(raw)
        if type(m)is not dict or set(m)!=set(('version','corpus','typed','lexical','atlas','composer','encoder','composer_config','parts')) or canonical(m)!=raw or type(m['version'])is not int or m['version']!=1 or m['corpus']!=expected.corpus_pin or m['typed']!=expected.typed_pin or SensePin(**m['lexical'])!=expected.lexical_pin or m['atlas']!=expected.atlas_pin or m['composer']!=expected.composer_pin or m['encoder']!=encoder_pin:raise ValueError('mixed-generation bundle')
        if type(m['parts'])is not list or len(m['parts'])!=3:raise ValueError('bundle component count')
        cfg=m['composer_config']
        if type(cfg)is not dict or set(cfg)!=set(('width','block_size','prepared')) or type(cfg['prepared'])is not bool:raise ValueError('bounded composer policy')
        pos=i+4+n;parts=[]
        for item in m['parts']:
            if type(item)is not list or len(item)!=2 or type(item[0])is not int or not 0<item[0]<=len(blob)-pos:raise ValueError('bounded component length')
            length,digest=item;b=blob[pos:pos+length];pos+=length
            if sha256(b).hexdigest()!=digest:raise ValueError('bundle component integrity')
            parts.append((b,digest))
        if pos!=len(blob):raise ValueError('trailing bundle bytes')
        corpus=restore_source_archive(parts[0][0],keys,projection,expected_archive=parts[0][1],expected_owner=expected.corpus_pin);composer=ContextComposer(corpus,context_weights,**cfg)
        if composer.coordinate_pin!=expected.composer_pin:raise ValueError('composer receiver identity mismatch')
        typed=TypedSourceJournal.restore(atlas,parts[1][0],expected_pin=expected.typed_pin,expected_archive=parts[1][1])
        lexical=restore_lexical_archive(parts[2][0],corpus,composer,atlas,word_encoder,expected_archive=parts[2][1],expected_owner=expected.lexical_pin,expected_encoder=encoder_pin)
        return BundleOwners(corpus,composer,typed,lexical)
    except (TypeError,KeyError,AttributeError,UnicodeError) as e:raise ValueError('malformed knowledge bundle') from e
