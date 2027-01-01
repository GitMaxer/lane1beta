"""P73 exact archived native BPE + held Unicode lexical lattice audit."""
from __future__ import annotations
from dataclasses import replace
import argparse,collections,gzip,hashlib,json,statistics,struct
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from sidecar import *
from ziwago.app import tokenizer as nt
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

PINS={'ca3':'218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a',
      'history':'63351c1e7fab92a661f7e0241fd1d3bd66f64dbeda828a30bf0d7d84db00c213',
      'native_tokenizer':'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',
      'native_flat':'65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'}
HELD=(
    ' Ира follows Лев ', 'patient=Петър', 'Ира Ира Ира', 'Cafe\u0301 café Café CAFE',
    'Latin A Cyrillic А Latin e Cyrillic е', '👩🏽\u200d💻 builds 👨\u200d👩\u200d👧\u200d👦',
    '日本語 中文 한국어', 'नमस्ते क्\u200dष Bengali বাংলা', 'العَرَبِيَّة שָׁלוֹם',
    '  alpha\r\nbeta\t ', '\u00a0\tPetăr Петър\u2003\u00a0', '\ufffd literal replacement \ufffd',
    '🇧🇬🇷🇺 flags 🇺🇸', 'word-word word’s compound', '𐍈 𝒜 ✈️ e\u0301',
    'abc123 123.45 １２３', 'fullwidth Ａ A K K', 'zero\u200dwidth soft\u00adhyphen',
    '🏳️\u200d🌈 👋🏻 👋🏿', 'first first second first', 'x\u0308\u0301 \u0301alone',
    'Mira Мira MIRA Mira', 'αβγ Arábica ١٢٣', 'mañana mañana\nmañana',
    '  tab\t space  multiple\r\n', 'C++ C# id_42 42nd', 'a\u200cb a\u200db',
    '\u2028line separator\u2029 paragraph', 'é e\u0301 Е́ É', '🧑🏾\u200d🚀 x 🧑🏾\u200d🚀',
)
ORTH_PAIRS=(('anchor','anchro','adjacent_transposition'),('anchor','ancho','deletion'),('anchor','ancchor','insertion'),
    ('anchor','xanchor','prefix_insertion'),('anchor','anchora','suffix_insertion'),('anchor','rohcna','reversal'),
    ('café','cafe\u0301','canonical_unicode'),('Cafe','cafe','case_variant'),('Ира','Ирa','homoglyph'),
    ('Mira','Мira','homoglyph'),('Petar','Petаr','homoglyph'),('Marie','Maria','similar_distinct_name'),
    ('Алекс','Алена','similar_distinct_name'),('Кот','Код','near_form_distinct'),('Ａ','A','fullwidth_distinct'),
    ('word','world','near_form_distinct'),('one','hazel','unrelated'),('поле','вечер','unrelated'))


def native_exact(text):
    v,m,c=nt._worker_bpe_state();out=[]
    for p in nt._GPT2_PAT.findall(text):out.extend(nt._bpe_encode_piece(p,v,m,c))
    return out


def native_encode(text,mode):return Flat.encode_text(None,text)if mode=='flat_prefix'else native_exact(text)


def load(ca3,history,assets):
    import ziwago.organism.flat as fm
    for k,p in [('ca3',ca3),('history',history),('native_tokenizer',Path(nt.__file__)),('native_flat',Path(fm.__file__))]:require(sha(p.read_bytes())==PINS[k],k+' hash')
    codec=Codec(assets/'vocab.json',assets/'merges.txt');nt._init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'))
    datasets={'ca3':[],'history':[],'held':[]}
    with gzip.open(ca3)as f:
        for i,row in enumerate(json.load(f)['results']):
            for j,z in enumerate(row['raw_guard']['rows']):datasets['ca3'].append((f'ca3/{i}/{j}',z['ids'],z['text'].encode(),'flat_prefix','native_q',z['q_sha']))
    for k,rows in json.load(open(history)).items():
        for i,r in enumerate(rows):
            for j,h in enumerate(r['history']):datasets['history'].append((f'wave21/{k}/{i}/{j}',h['ids'],h['text'].encode(),'flat_prefix','history_seal',h['seal']))
    for i,text in enumerate(HELD):
        for mode in ('exact','flat_prefix'):datasets['held'].append((f'held/{i}/{mode}',native_encode(text,mode),text.encode(),mode,'none',None))
    require(tuple(map(len,datasets.values()))==(1020,156,60),'frozen source denominator')
    return codec,datasets


def row_object(codec,row):
    scope,ids,raw,mode,kind,witness=row
    return Sidecar(codec,ids,raw,mode,scope,kind,witness)


def refused(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('unsafe lexical claim accepted')


def audit_dataset(codec,rows):
    c=collections.Counter();packet_sizes=[];id_sizes=[];raw_sizes=[];pins=[];tokens_unique=set();content_unique=set();scope_set=set();history_witnesses=set();meta=[]
    proxy=SimpleNamespace(_id_to_token_raw=codec.raw_tokens)
    for row in rows:
        scope,ids,raw,mode,kind,witness=row
        require(native_encode(raw.decode('utf-8'),mode)==ids,'archived actual native tokenization mismatch')
        c['native_encode_ids_exact']+=1
        side=row_object(codec,row);ticket=side.ticket_fixture();c['rows']+=1
        require(side.ids==tuple(ids)and side.original==raw and side.witness_sha==witness,'native ordered source/witness altered')
        c['witness_and_ids_exact']+=1;c['token_count']+=len(ids);c['presented_bytes']+=len(side.presented);c['original_bytes']+=len(raw)
        c['native_whole_decode_exact']+=int(Flat.decode_tokens(proxy,ids).encode()==side.presented)
        if any('\u0400'<=ch<='\u052f'for ch in raw.decode()):c['cyrillic_record_rows']+=1
        if mode=='flat_prefix':
            c['synthetic_prefix_rows']+=1;c['stripped_original_bytes']+=len(raw)-(side.source_right-side.source_left)
        require(side.scope not in scope_set,'record scope collision');scope_set.add(side.scope);pins.append(side.packet_pin)
        tokens_unique.add(side.token_stream_sha);content_unique.add(side.source_content_sha)
        if witness:history_witnesses.add(witness)
        packet_sizes.append(len(side.packet()));id_sizes.append(2*len(ids));raw_sizes.append(len(raw))
        restored=Sidecar.restore(codec,side.packet(),ticket)
        require(restored.packet()==side.packet()and restored.ids==side.ids and restored.original==raw and restored.lexemes==side.lexemes and restored.units==side.units and restored.scalar_spans==side.scalar_spans and restored.grapheme_spans==side.grapheme_spans and restored.witness_sha==witness,'canonical roundtrip')
        c['packet_roundtrip_exact']+=1
        for layer in ('token','scalar','grapheme','unit','lexeme'):
            vals=[];seen=collections.defaultdict(list)
            for i,z in enumerate(side.layer(layer)):
                ref=side.ref(layer,i,ticket);view=side.resolve(ref,ticket);vals.append(view.raw)
                require(view.raw==side.presented[z.start:z.end]and side.piece_bytes(view.token_slices)==view.raw,'token intersections')
                if view.original_range is not None:
                    a,b=view.original_range;require(raw[a:b]==view.raw,'exact original byte map');c['original_mapped_spans_exact']+=1
                else:c['original_unmapped_spans']+=1
                c[layer+'_spans_exact']+=1
                if view.token_ids is None:
                    c[layer+'_not_token_aligned']+=1;refused(lambda:side.by_range(z.start,z.end,'token',ticket));c['partial_token_export_refused']+=1
                else:require(codec.observed(list(view.token_ids))[1]==view.raw,'exact native token slice')
                if layer=='token':
                    if not view.scalar_aligned:
                        c['partial_scalar_tokens']+=1;require(view.text is None,'invented decoded glyph')
                        refused(lambda:side.by_range(z.start,z.end,'scalar',ticket));c['split_scalar_refused']+=1
                        # Native per-token decode reports replacement; do not
                        # count literal U+FFFD in valid tokens as invented.
                        c['native_partial_token_replacement_glyphs']+=Flat.decode_tokens(proxy,[ids[i]]).count('\ufffd')
                    if not view.grapheme_aligned:
                        c['partial_grapheme_tokens']+=1;refused(lambda:side.by_range(z.start,z.end,'grapheme',ticket));c['split_grapheme_refused']+=1
                    if (z.start,z.end)not in side._lexeme_lookup:
                        refused(lambda:side.by_range(z.start,z.end,'lexeme',ticket));c['nonlexeme_token_claim_refused']+=1
                if layer=='grapheme' and len(view.token_slices)>1:c['grapheme_cross_token']+=1
                if layer=='lexeme':
                    seen[view.content_sha].append(view.record_occurrence_sha)
                    if len(view.token_slices)>1:c['lexeme_cross_token']+=1
                    if len(view.scripts)>1:c['mixed_script_lexemes']+=1
                    require(view.lexical_type in ('alphabetic','numeric','alphanumeric'),'exact coarse lexical type')
                    c['lexeme_type_'+view.lexical_type]+=1
                    require(view.text is not None and view.grapheme_aligned,'whole lexeme text')
                    f=side.orthographic(ref,ticket);require(f.shape==(64,)and np.all(np.isfinite(f)),'finite detached orthographic hint')
            if layer!='lexeme':
                require(b''.join(vals)==side.presented,'full partition coverage '+layer);c[layer+'_partition_rows_exact']+=1
            else:
                for hashes in seen.values():
                    if len(hashes)>1:
                        require(len(set(hashes))==len(hashes),'repeated span occurrence collapsed')
                        c['repeated_lexeme_occurrences_distinct']+=len(hashes)
        # Every non-scalar UTF8 byte boundary rejected as textual boundary.
        for j in range(1,len(side.presented)):
            if j not in side._scalar_boundary:
                refused(lambda:side.by_range(0,j,'scalar',ticket));c['partial_scalar_boundary_refused']+=1
        # All guard failures leave immutable packet and token stream unchanged.
        ref=side.ref('token',0,ticket)
        for fn in (lambda:side.resolve(ref,replace(ticket,scope='foreign')),
                   lambda:side.resolve(ref,replace(ticket,packet_pin='0'*64)),
                   lambda:side.resolve(replace(ref,end=ref.end+1),ticket),
                   lambda:side.resolve(replace(ref,index=True),ticket),
                   lambda:side.resolve(replace(ref,scope='foreign'),ticket),
                   lambda:side.by_range(-1,1,'raw',ticket),
                   lambda:side.by_range(0,len(side.presented)+1,'raw',ticket)):
            refused(fn);c['bad_span_scope_refused']+=1
        malformed=bytearray(side.packet());malformed[-33]^=1
        refused(lambda:Sidecar.restore(codec,bytes(malformed),ticket));c['bad_packet_refused']+=1
        refused(lambda:Sidecar.restore(codec,side.packet(),replace(ticket,scope='other')));c['bad_packet_refused']+=1
        require(side.packet_pin==pins[-1]and side.original==raw and side.ids==tuple(ids),'refusal mutated source')
        meta.append({'scope':scope,'packet_pin':side.packet_pin,'token_stream_sha':side.token_stream_sha,'presented_sha':side.presented_sha,
                     'content_sha':side.source_content_sha,'witness_kind':kind,'witness_sha':witness,'n_ids':len(ids),'scalar_n':len(side.scalar_spans),'grapheme_n':len(side.grapheme_spans),'lexeme_n':len(side.lexemes)})
    require(len(set(pins))==len(rows),'record-local span pin collision')
    c['distinct_token_streams']=len(tokens_unique);c['distinct_raw_contents']=len(content_unique);c['distinct_opaque_witnesses']=len(history_witnesses)
    c['distinct_record_pins']=len(set(pins))
    sizes=lambda x:dict(min=min(x),median=statistics.median(x),max=max(x),total=sum(x))
    return {'counts':dict(c),'sizes':{'packet_bytes':sizes(packet_sizes),'uint16_ids_only_bytes':sizes(id_sizes),'raw_original_bytes':sizes(raw_sizes)},'receipts':meta}


def special_controls(codec):
    c=collections.Counter();v={b:i for i,b in enumerate(codec._bytes)if len(b)==1}
    def byte_ids(b):return [v[bytes([x])]for x in b]
    for malformed in (b'\xd0',b'\x90',b'\xc0\x80',b'\xed\xa0\x80',b'\xf4\x90\x80\x80',b'\xff'):
        refused(lambda:Sidecar(codec,byte_ids(malformed),None,'presented_only','invalid'));c['invalid_utf8_stream_refused']+=1
    for invalid in ([CONTROL],[CONTROL+1],[-1],[True],['1'],[],[0]*4097):
        refused(lambda:Sidecar(codec,invalid,None,'presented_only','invalid'));c['invalid_token_or_extent_refused']+=1
    largest=max(codec._bytes,key=len);tid=codec._bytes.index(largest);require(len(largest)*MAX_TOKENS>MAX_BYTES,'bounded-size fixture')
    refused(lambda:Sidecar(codec,[tid]*MAX_TOKENS,None,'presented_only','invalid'));c['overlong_presented_refused']+=1
    # Complete observed token stream may be reconstructed without claiming an
    # original raw text witness; exact lexical range still available.
    for i,text in enumerate(HELD):
        raw=text.encode();ids=native_encode(text,'flat_prefix');x=Sidecar(codec,ids,raw,'flat_prefix',f'original/{i}');z=Sidecar(codec,ids,None,'presented_only',f'only/{i}')
        require(z.original is None and z.token_stream_sha==x.token_stream_sha and z.presented==x.presented,'presented-only identity')
        require(all(z.resolve(z.ref('lexeme',j,z.ticket_fixture()),z.ticket_fixture()).original_range is None for j in range(len(z.lexemes))),'invented original coordinate')
        c['presented_only_no_original_exact']+=1
    for i,text in enumerate(('hello','Ира','café','👩🏽\u200d💻','e\u0301')):
        raw=text.encode();a=native_exact(text);b=byte_ids(raw)
        x=Sidecar(codec,a,raw,'exact',f'seg/{i}');y=Sidecar(codec,b,raw,'exact',f'seg/{i}')
        require(x.presented==y.presented and x.source_content_sha==y.source_content_sha,'same-byte source')
        if a!=b:require(x.token_stream_sha!=y.token_stream_sha and x.packet_pin!=y.packet_pin,'different observed token segmentation collapsed');c['same_byte_distinct_tokenization_preserved']+=1
        else:c['same_byte_canonical_already_bytewise']+=1
    raw='  name  '.encode();ids=native_encode(raw.decode(),'flat_prefix')
    sample=Sidecar(codec,ids,raw,'flat_prefix','scope');t=sample.ticket_fixture()
    refused(lambda:Sidecar(codec,ids,raw,'exact','scope'));c['wrong_transform_refused']+=1
    refused(lambda:Sidecar(codec,ids,b'different','flat_prefix','scope'));c['wrong_transform_refused']+=1
    refused(lambda:Sidecar(codec,ids,raw,'presented_only','scope'));c['wrong_transform_refused']+=1
    # Equal canonical stream from *different raw originals* remains distinct
    # original identity and packet. No need to invent whitespace from IDs.
    other=Sidecar(codec,ids,b'name','flat_prefix','scope');require(other.token_stream_sha==sample.token_stream_sha and other.source_content_sha!=sample.source_content_sha and other.packet_pin!=sample.packet_pin,'original typography collapsed');c['stripped_typography_distinct']=1
    duplicate=Sidecar(codec,ids,raw,'flat_prefix','other_scope');require(duplicate.token_stream_sha==sample.token_stream_sha and duplicate.packet_pin!=sample.packet_pin,'record scope collapsed');c['distinct_scope_same_source']=1
    replay=Sidecar(codec,ids,raw,'flat_prefix','scope');require(replay.packet()==sample.packet(),'same scope exact replay changed');c['same_scope_exact_replay']=1
    # Coherent rehash but inconsistent claimed metadata, trailing payload and
    # wrong source codec/policy: external ticket alone insufficient.
    packet=sample.packet();body=packet[:-32];p=len(MAGIC)+4;n=int.from_bytes(body[len(MAGIC):p],'big');h=json.loads(body[p:p+n])
    for updates in ({'content_sha':'0'*64},{'token_stream_sha':'0'*64},{'codec':'0'*64},{'policy':'different'},{'n_ids':True},{'raw_bytes':-1}):
        header=jam(dict(h,**updates));bad=MAGIC+len(header).to_bytes(4,'big')+header+body[p+n:];bad+=hashlib.sha256(bad).digest()
        refused(lambda:Sidecar.restore(codec,bad,replace(t,packet_pin=bad[-32:].hex())));c['rehash_inconsistent_refused']+=1
    bad=body+b'\0';bad+=hashlib.sha256(bad).digest();refused(lambda:Sidecar.restore(codec,bad,replace(t,packet_pin=bad[-32:].hex())));c['rehash_inconsistent_refused']+=1
    return dict(c)


def orthography(codec):
    out=[]
    for i,(a,b,kind)in enumerate(ORTH_PAIRS):
        x=Sidecar(codec,native_exact(a),a.encode(),'exact',f'orth/{i}/a');y=Sidecar(codec,native_exact(b),b.encode(),'exact',f'orth/{i}/b')
        require(len(x.lexemes)==len(y.lexemes)==1,'held word form fixture')
        tx=x.ticket_fixture();ty=y.ticket_fixture();rx=x.ref('lexeme',0,tx);ry=y.ref('lexeme',0,ty)
        require(x.resolve(rx,tx).content_sha!=y.resolve(ry,ty).content_sha and x.token_stream_sha!=y.token_stream_sha,'distinct spelling identity collapsed')
        scores={}
        for mode in ('bag','relative','shuffled_relative'):
            f=x.orthographic(rx,tx,mode).astype(np.float64);g=y.orthographic(ry,ty,mode).astype(np.float64)
            n=np.linalg.norm(f)*np.linalg.norm(g);scores[mode]=float(np.dot(f,g)/n)if n else None
        out.append({'pair':[a,b],'kind':kind,'exact_content_distinct':True,'exact_token_stream_distinct':True,'cosine':scores,
                    'source_scripts':[x.resolve(rx,tx).scripts,y.resolve(ry,ty).scripts]})
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('ca3',type=Path);p.add_argument('history',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();codec,data=load(a.ca3,a.history,a.assets)
    result={'scope':'actual archived BPE source bytes/order + detached complete Unicode lattice; no live owner/fact/occurrence authority or native sensory mutation',
            'pins':PINS,'codec_pin':codec.pin,'unicode_policy':POLICY,'shared_codec_raw_token_payload_bytes':codec.shared_token_byte_payload,
            'datasets':{k:audit_dataset(codec,v)for k,v in data.items()},'controls':special_controls(codec),'soft_orthography':orthography(codec)}
    a.out.write_text(json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
