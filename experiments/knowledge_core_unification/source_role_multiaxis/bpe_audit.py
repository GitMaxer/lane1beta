from pathlib import Path
import importlib.util
root=Path(".")
files=[root/"source/main/ziwago/app/tokenizer.py",root/"native_pilot/assets_preflight/data/gpt2/vocab.json",root/"native_pilot/assets_preflight/data/gpt2/merges.txt"]
assert [sha(p.read_bytes())for p in files]==["5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137","196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"]
spec=importlib.util.spec_from_file_location("public_gpt2_tokenizer",files[0]);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod._init_bpe_worker(*map(str,files[1:]))
vocab,merges,cache=mod._worker_bpe_state();inv={i:s for s,i in vocab.items()}
train,tests=dataset();model=Compiler(grounding(),train);classes=defaultdict(list);counts=defaultdict(int)
for case,o,expect in tests:
    c=model.compile(o.raw)
    if c["status"]!="candidate":continue
    ids=tuple(t for p in mod._GPT2_PAT.findall(" "+o.raw.decode())for t in mod._bpe_encode_piece(p,vocab,merges,cache));pieces=[bytes(mod._GPT2_BYTE_DECODER[x]for x in inv[t])for t in ids];assert b"".join(pieces)==b" "+o.raw
    intervals=[];i=0
    for t,p in zip(ids,pieces):intervals.append((i,i+len(p),t,p));i+=len(p)
    for x in c["spans"]:
        a,b=x["start"]+1,x["end"]+1;hits=[i for i in intervals if i[0]<b and i[1]>a];assert hits and b"".join(i[3]for i in hits)[a-hits[0][0]:b-hits[0][0]]==x["literal"].encode()
        # Native role-source contract permits only whitespace outside exact span.
        joined=b"".join(pieces);assert all(ch in b" \t\r\n"for ch in joined[hits[0][0]:a]+joined[b:hits[-1][1]])
        counts["spans"]+=1;counts["multi_bpe"]+=len(hits)>1;counts["unicode"]+=not x["literal"].isascii()
        def invalid_utf8(p):
            try:p.decode("utf8");return False
            except UnicodeError:return True
        counts["split_utf8"]+=any(invalid_utf8(i[3])for i in hits)
    counts["raw_rows"]+=1
    key=tuple([expect["context"],expect["roles"]["giver"],expect["roles"]["receiver"],expect["requested_role"]])
    value=tuple([c["context"],c["roles"]["giver"],c["roles"]["receiver"],c["requested_role"],c["partner_role"],c["partner"]])
    classes[key].append(value)
assert all(len(v)==6 and len(set(v))==1 for v in classes.values())
print(json.dumps(dict(counts=counts,equivalence_groups=len(classes),variants_per_group=6,all_exact=True),sort_keys=True))
