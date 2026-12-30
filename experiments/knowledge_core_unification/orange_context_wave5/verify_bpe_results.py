#!/usr/bin/env python3
"""Independent raw receipt and fixed-inventory verification, no training."""
import argparse,hashlib,json
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
from compiler import grounding,dataset,Compiler
from bpe_input import BPECodec
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.tokenizer import _init_bpe_worker

def need(ok,msg):
    if not ok:raise ValueError(msg)

def verify(p,assets):
    codec=BPECodec(assets);_init_bpe_worker(str(assets/"vocab.json"),str(assets/"merges.txt"))
    tr,te=dataset();compiler=Compiler(grounding(),tr);inv={hashlib.sha256(o.raw).hexdigest():(family,o,label)for family,o,label in te};need(len(inv)==len(te),"duplicate raw input")
    data=json.loads(p.read_text());need(data["status"]=="complete","incomplete")
    counts=Counter()
    for panel in data["panels"]:
        groups=defaultdict(list);used=set()
        need(panel["write_rows"]==16 and panel["owner_exact"] and panel["readback_receiver_exact"] and not panel["release_permitted"],"owner scope")
        for r in panel["records"]:
            family,o,label=inv[r["raw_sha"]];need(r["raw_sha"] not in used and r["case"]==o.sid and label["status"]=="candidate" and r["raw"].encode()==o.raw,"fixture receipt")
            used.add(r["raw_sha"]);c=compiler.compile(o.raw);need(c["status"]=="candidate" and not c["authority"],"chart candidate mismatch")
            ids,spans=codec.receipt(o.raw,c["spans"])
            need(list(ids)==r["token_ids"]==ZiwagoPureSynapticDialogueOrganismV14.encode_text(None,o.raw.decode()),"native BPE replay")
            need(json.loads(json.dumps([asdict(s)for s in spans]))==r["spans"],"exact reversible span receipt")
            key=[label["roles"]["giver"],label["roles"]["receiver"],label["context"],label["requested_role"]]
            need(key==r["key"],"input role mismatch")
            address=["orange-context-v1","world",key[3],list(zip(("giver","receiver","context"),key[:3]))]
            need(hashlib.sha256(json.dumps(address,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()==r["address"],"address pin")
            cp={tuple(["chart",sid,*refs])for sid,refs in c["evidence"]};actual={tuple(s)for s in r["input_proof"] if s[0]=="chart"}
            need(cp==actual,"ground/role chart evidence drift")
            need(len({ref[0]for _,ref in r["source_proof"]})>=2,"current whole source proof")
            groups[tuple(key)].append(r);need(r["row"]==r["selected"],"scoped row")
            trace=r["apical"];need(trace["marker_only"] and not trace["execution_permitted"] and trace["row"]==r["row"]
                                  and trace["trace"]==[1200+r["row"],1300+r["row"]],"trace address receipt")
            counts["source_scoped_reads"]+=1;counts["marker_trace_exact"]+=1
            need(trace["legacy_q_trace"]==[1200+trace["legacy_q_row"],1300+trace["legacy_q_row"]],"legacy marker")
            counts["global_q_marker_exact"]+=trace["legacy_q_row"]==r["row"]
            counts[r["kind"]]+=1;counts["literal_spans"]+=len(spans)
            counts["multi_bpe"]+=sum(x.multi_token for x in spans);counts["split_utf8"]+=sum(x.split_utf8 for x in spans)
        need(len(groups)==16 and all(len(g)==6 and sum(x["kind"]=="enroll" for x in g)==1 and len({x["row"]for x in g})==1 for g in groups.values()),"held surface group")
        for n in panel["negative"]:
            family,o,label=inv[n["raw_sha"]]
            need(n["raw_sha"]not in used and n["case"]==o.sid and n["raw"].encode()==o.raw and label["status"]!="candidate" and n["selected"]is None and n["status"]!="observed","negative source admitted")
            used.add(n["raw_sha"]);counts["negative_refused"]+=1;counts[n["status"]]+=1
        need(len(used)==len(inv)==146,"incomplete case inventory")
        need(panel["stale_stage_refused"] and panel["revoked_source_and_new_wrapper_refused"] and panel["unaffected_after_revoke"]==15,"revocation check")
        counts["stale_stage_refused"]+=1;counts["revoked_pole_no_repin"]+=1;counts["unaffected_after_revoke"]+=15;counts["seeds"]+=1
    return dict(counts)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path",type=Path);p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    print(json.dumps(verify(a.path,a.assets),indent=2,sort_keys=True))
