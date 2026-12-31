# Independent exact public GPT2 assets and native literal receipt boundary audit.
from pathlib import Path
import importlib.util,ast
root=Path(".")
files=[root/"source/main/ziwago/app/tokenizer.py",root/"native_pilot/assets_preflight/data/gpt2/vocab.json",root/"native_pilot/assets_preflight/data/gpt2/merges.txt"]
assert [sha(p.read_bytes())for p in files]==["5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137","196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"]
spec=importlib.util.spec_from_file_location("public_gpt2_tokenizer",files[0]);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod._init_bpe_worker(*map(str,files[1:]))
vocab,merges,cache=mod._worker_bpe_state();inv={i:s for s,i in vocab.items()}
def encode(raw):return tuple(t for p in mod._GPT2_PAT.findall(" "+raw.decode("utf8"))for t in mod._bpe_encode_piece(p,vocab,merges,cache))
# Execute EXACT isolated literal receipt class and name validation only, not
# pilot_scope module, writer/readout, model state, or actual native owner.
p=root/"pole_writer/pilot_scope.py";source=p.read_bytes()
assert sha(source)=="cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa"
tree=ast.parse(source)
nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name in ("name","LiteralOccurrence")]
assert len(nodes)==2
scope={"dataclass":dataclass,"hashlib":hashlib};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),"exec"),scope)
queries=source_panel();truth=teacher_inventory(queries,observed_facts());out=[];counts=defaultdict(int)
for q in queries:
    ids=encode(q.raw);pieces=[bytes(mod._GPT2_BYTE_DECODER[c]for c in inv[t])for t in ids];whole=b"".join(pieces);assert whole==b" "+q.raw and EOS not in ids
    iv=[];i=0
    for t,b in zip(ids,pieces):iv.append((i,i+len(b),t));i+=len(b)
    spans={}
    for x in (q.cue,q.context):
        a,b=x.start+1,x.end+1;hits=[i for i in iv if i[0]<b and i[1]>a];assert hits and whole[a:b]==x.literal.encode() and all(c in b" \t\r\n"for c in whole[hits[0][0]:a]+whole[b:hits[-1][1]])
        spans[x.role]=[t for _,_,t in hits];counts["exact_span"]+=1
    t=truth[q.source_id];teacher_ids=[]
    if t["status"]=="known":
        teacher_ids=encode(t["response"].encode());assert len(teacher_ids)==1 and teacher_ids[0]not in ids and teacher_ids!=(spans[q.cue.role][0],);counts["answer_id_absent"]+=1
    if q.source_status=="witnessed":
        r=cue_receipt(q,scope["LiteralOccurrence"]);assert r.key==q.key and r.raw==q.raw and r.raw_sha==sha(q.raw);counts["exact_literal_receipt"]+=1
    else:
        try:cue_receipt(q,scope["LiteralOccurrence"])
        except ValueError:counts["negative_source_refused"]+=1
        else:raise AssertionError("invalid input receipt")
    out.append(dict(source_id=q.source_id,prompt_ids=ids,spans=spans,teacher_ids=teacher_ids))
counts["rows"]=len(out);counts["distinct_bpe"]=len({tuple(x["prompt_ids"])for x in out});assert counts["rows"]==counts["distinct_bpe"]==54
print(json.dumps(dict(counts=counts,name_ids={n:encode(n.encode())for n in NAMES},raw=out),sort_keys=True,separators=(",",":")))
