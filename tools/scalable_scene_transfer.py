"""Separate long-form transfer audit. Only the fixture writer sees the templates."""
import argparse
import json
import os
from pathlib import Path
import sys


def examples(rows):
    for prompt,answer in rows:
        first,link,other=answer.removesuffix(".").split()
        phrase={"to":"sent it directly to","from":"received it from"}[link]
        yield dict(prompt=prompt,answer=f"{first} {phrase} {other}.",group=" ".join(sorted((first,other))))


def prepare(root,seed):
    from scalable_composition import lessons, questions
    if seed==42:
        train,hold=lessons()
    elif seed==43:
        train,hold=lessons(("Paul","Mike","Jane","Alex","Peter","Anna","John","Tom"))
    else:
        raise ValueError("No matching paired training calibration")
    train=list(examples(questions(train)))
    hold=list(examples(questions(hold,alternate=True)))
    if {r["group"] for r in train} & {r["group"] for r in hold}:
        raise RuntimeError("Pair leakage")
    root.mkdir(exist_ok=True,parents=True)
    for name,rows in [("lessons",train),("probe",hold)]:
        with (root/(name+".jsonl")).open("x", encoding="utf-8") as f:
            for r in rows:
                print(json.dumps(r),file=f)


def refit(core,io,source,directory,model):
    """Re-estimate the read time from the TRAIN split, retaining the spike tape."""
    import torch
    from scalable_composition import fit
    from scalable_continuity import compact,fit_read
    from scalable_reduce import validate
    plan=model["plan"]
    if plan["split"]!="train" or plan["world"]!=1 or plan["short"] or model["skipped_fresh"]:
        raise ValueError("This controlled refit needs one complete unfiltered actor")
    iterator=io.records(source,split="train")
    cursor=0
    rows,lengths,shards=[],[],[]
    for i,name in enumerate(sorted(model["ledger"])):
        shard=io.load(directory/name)
        validate(shard,plan,i,0,cursor,io.key)
        for key,off,chunk,lo,hi in shard["receipts"]:
            row=next(iterator)
            tokens=core.encode_text(row.answer)+[core.eos_token_id]
            if (chunk or (key,off)!=(row.key,row.cursor) or tokens!=shard["y"][lo:hi].tolist()):
                raise ValueError("Unpaired or segmented training sample")
            rows.append((row.prompt,row.answer))
            lengths.append(hi-lo)
        cursor=shard["cursor"]
        shards.append(shard)
    if next(iterator,None) is not None:
        raise ValueError("Incomplete train tape")
    data={k:torch.cat([s[k] for s in shards]) for k in ("x","fresh","y")}
    data.update(rows=rows,lengths=lengths)
    base=data["x"][:,:516]
    gate,expanded,metrics=fit_read(core,data,base,model["ridge"])
    if not torch.equal(expanded[:,644:],data["x"][:,644:]):
        raise ValueError("The fixed direction channel changed")
    loop=core.spiking_language_loop
    io.voice.record(stage="timing",rows=len(rows),**metrics)
    loop.partner_gate=gate
    fit(core,dict(data,x=expanded))
    return compact(loop,data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--prepare",type=int)
    parser.add_argument("--profile",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--refit-read",action="store_true")
    parser.add_argument("--publish",type=Path)
    parser.add_argument("--export-only",action="store_true")
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    if args.prepare:
        return prepare(args.directory,args.prepare)
    import scalable_learning as io
    if os.name=="nt":
        io.verify_job()
    import torch
    from scalable_reduce import unpack
    from scalable_continuity import reply
    from scalable_role_probe import new_surface
    torch.set_grad_enabled(False)
    model=io.load(args.model)
    cfg=model["basis"]["cfg"]
    source=args.directory/"lessons.jsonl"
    test=args.directory/"probe.jsonl"
    if (io.digest(source)!=model["plan"]["source"] or
            any(io.digest(args.directory/name)!=sha for name,sha in model["ledger"].items())):
        raise ValueError("Modified training data")
    core=io.build_actor(cfg,args.profile)
    loop=core.spiking_language_loop
    if io.signature(core,cfg)!=model["basis"] or model["ids"]!=loop.token_ids:
        raise ValueError("Incompatible body")
    if args.refit_read:
        decoder=refit(core,io,source,args.directory,model)
    else:
        loop.w_projector.copy_(unpack(model,"cpu"))
        decoder={k:model[k] for k in ("format","ids","active","counts","W","unseen")}
        decoder["basis"]=dict(features=loop.d_features)
    if args.publish:
        payload=dict(io.load(args.profile),decoder=decoder,partner_gate=loop.partner_gate,
                     projector_sha=io.voice.fingerprint(loop.w_projector),
                     training_model=io.digest(args.model),timing_refit=args.refit_read)
        io.atomic(args.publish,payload)
        io.voice.restore(core,io.load(args.publish),"native")
        io.voice.record(stage="published",sha256=io.digest(args.publish),bytes=args.publish.stat().st_size)
    if args.export_only:
        if not args.publish:
            parser.error("--export-only requires --publish")
        return
    groups={json.loads(line)["group"] for line in source.read_text(encoding="utf-8").splitlines()}
    rows=[json.loads(line) for line in test.read_text(encoding="utf-8").splitlines()]
    if any(row["group"] in groups for row in rows):
        raise ValueError("Repeated pair")
    io.voice.record(stage="transfer",profile=io.digest(args.profile),model=io.digest(args.model),
                    source=io.digest(source),probe=io.digest(test),support=len(model["active"]),
                    timing_refit=args.refit_read)
    for condition in ("original","combined"):
        with core.evaluation_context():
            for i,row in enumerate(rows):
                result=reply(core,io,cfg,new_surface(row["prompt"],condition),limit=12)
                gold=core.encode_text(row["answer"])+[core.eos_token_id]
                io.voice.record(stage="trial",condition=condition,index=i,**result,
                                gold=gold,expected=row["answer"],exact=result["ids"]==gold)


if __name__=="__main__":
    main()
