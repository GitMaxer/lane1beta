"""Research-only type/occurrence receipt and conservative native binding adapter."""
import hashlib,re
from ziwago.cognition.memory.role_filler import _literal_span_pattern
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER

def digest(data):return hashlib.sha256(data).hexdigest()

def bytes_for(vocab,i):
    if type(i) is not int or i not in vocab or i==50256:raise ValueError("invalid input token")
    return bytes(_GPT2_BYTE_DECODER[c] for c in vocab[i])

def analyze(binder,text,ids,vocab):
    b=b''.join(bytes_for(vocab,i) for i in ids);decoded=b.decode('utf-8','strict')
    # Match the actual Flat.encode_text canonical leading-space convention.
    if decoded != ' '+text.strip() or text!=text.strip():raise ValueError("source text does not match observed BPE")
    offsets=[0]
    for ch in decoded:offsets.append(offsets[-1]+len(ch.encode('utf-8')))
    starts=[0]
    for i in ids:starts.append(starts[-1]+len(bytes_for(vocab,i)))
    all_spans=[]
    original=binder.dynamic_stdp_role_map
    # Evaluate eligibility with the native extractor in isolation, not a new parser.
    # Clone map into an equal binder instance so never mutate live dictionary.
    for filler,role in sorted(original.items()):
        if not filler or not role:raise ValueError("invalid learned label")
        probe=type(binder)();probe.dynamic_stdp_role_map={filler:role}
        eligible=probe.extract_slot_bindings(text)=={role:filler}
        for m in re.finditer(_literal_span_pattern(filler),text,flags=re.I):
            l,r=offsets[m.start()+1],offsets[m.end()+1]
            pieces=[]
            for j,(a,z) in enumerate(zip(starts,starts[1:])):
                if a<r and z>l:pieces.append([j,max(l,a)-a,min(r,z)-a])
            recovered=b''.join(bytes_for(vocab,ids[j])[a:z] for j,a,z in pieces)
            assert recovered==b[l:r]==m.group().encode('utf-8')
            all_spans.append(dict(role=role,filler=filler,start=l,end=r,source_hex=b[l:r].hex(),pieces=pieces,eligible=eligible))
    all_spans.sort(key=lambda x:(x['start'],x['end'],x['role'],x['filler']))
    role_groups={}
    for i,s in enumerate(all_spans):role_groups.setdefault(s['role'],[]).append(i)
    unsafe=set()
    reasons={}
    for role,ix in role_groups.items():
        if len(ix)!=1:
            unsafe.add(role);reasons.setdefault(role,[]).append('multiple_occurrences')
        if any(not all_spans[i]['eligible'] for i in ix):
            unsafe.add(role);reasons.setdefault(role,[]).append('native_ineligible')
    for i,a in enumerate(all_spans):
        for z in all_spans[i+1:]:
            if z['start']>=a['end']:break
            if a['start']<z['end'] and z['start']<a['end']:
                for r in {a['role'],z['role']}:
                    unsafe.add(r);reasons.setdefault(r,[]).append('overlapping_occurrences')
    safe={r:all_spans[ix[0]]['filler'] for r,ix in role_groups.items() if r not in unsafe}
    # Compute independently from actual native adapter and verify byte inverse.
    selected=[s for s in all_spans if s['role'] in safe]
    out=bytearray();l=0;edits=[]
    for s in selected:
        out.extend(b[l:s['start']]);a=len(out);label=s['role'].encode('utf-8');out.extend(label)
        edits.append(dict(canonical_start=a,canonical_end=len(out),source_hex=s['source_hex'],canonical_hex=label.hex(),occurrence=[s['start'],s['end']]))
        l=s['end']
    out.extend(b[l:])
    native=binder.rewrite_utterance_to_canonical_for_ca3(text,safe)
    assert bytes(out)==(' '+native).encode('utf-8')
    restored=reverse(bytes(out),edits)
    assert restored==b
    return dict(source_sha=digest(b),source_hex=b.hex(),ids=list(ids),spans=all_spans,bindings=safe,deferred={k:sorted(set(v)) for k,v in sorted(reasons.items())},canonical=native,canonical_sha=digest(bytes(out)),edits=edits)
def reverse(canonical,edits):
    result=bytearray(canonical);last=len(result)
    for e in reversed(edits):
        a,z=e['canonical_start'],e['canonical_end']
        if not 0<=a<z<=last or bytes(result[a:z])!=bytes.fromhex(e['canonical_hex']):raise ValueError("invalid transport receipt")
        result[a:z]=bytes.fromhex(e['source_hex']);last=a
    return bytes(result)
def verify(receipt,binder,text,ids,vocab):
    # Replay full evidence, rejecting stale map/bytes/pieces, not only the inverse.
    try:return receipt==analyze(binder,text,ids,vocab)
    except (ValueError,TypeError,KeyError,AssertionError):return False
