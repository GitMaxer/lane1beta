"""RFC15 resident evaluation vs all archived charts, actual same predictions.
CPU substage only; plus explicit scope extension control (not learned transfer).
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from semantic_atlas import AnchorStore, RoleBinding, PairSchema
from semantic_genome import restore, Gene, Chart, SemanticGenome, pair_codes
from genome_audit import Generator, SEEDS


def numeric_payload(m):
    """Logical fp64 scalar payload, excluding metadata/allocator overhead."""
    n=lambda g:g.center.size+g.scale.size+g.weights.size
    chart=sum(c.gains.size+c.bias.size for c in m.charts)
    shared=sum(n(g) for g in m.genes.values())+chart
    duplicated=sum(n(m.genes[k]) for c in m.charts for k in c.genes)+chart
    return dict(shared_bytes=shared*8,duplicated_bytes=duplicated*8,
                reduction=1-shared/duplicated,shared_modules=len(m.genes),
                chart_gene_references=sum(len(c.genes) for c in m.charts))


def kernel(model,worlds,ids):
    keys,features,cols=model._plan(ids);ix=model.schema.indices(cols)
    outputs=[]
    for store,bindings in worlds:
        q=np.asarray([pair_codes(model.schema,store,b,ix) for b in bindings],dtype=np.int16)
        g,_=model._contributions(q,cols,keys,features)
        outputs.append(np.stack([model.by_id[c].predict(g) for c in ids],axis=1))
    return np.concatenate(outputs),len(cols),len(keys),len(features)


def extend(model,worlds):
    """Explicit injective role-coordinate relabeling, no inferred alignment.
    Embed 12 canonical roles in a 32-role / 128D view and append unrelated
    fillers. Old numerical coordinates and contribution functions unchanged.
    Creates a diagnostic model only, not a persisted source migration.
    """
    schema=PairSchema(model.schema.roles+tuple(f"extra:{i:02}" for i in range(20)),model.schema.step)
    pin=model.pin+":explicit-extension";ix={p:i for i,p in enumerate(schema.pairs)}
    gene_map={};mock_genes={}
    for k,g in model.genes.items():
        features=tuple(tuple(ix[model.schema.pairs[i]] for i in f) for f in g.features)
        assert tuple(sorted(features))==features
        ng=Gene(schema,pin,features,g.center,g.scale,g.weights)
        mock_genes[ng.id]=ng;gene_map[k]=ng.id
    chart_map={};charts=[]
    for c in model.charts:
        pairs=sorted((gene_map[k],float(a)) for k,a in zip(c.genes,c.gains))
        parents=tuple(sorted(chart_map[k] for k in c.parents))
        nc=Chart(schema,pin,tuple(k for k,a in pairs),np.asarray([a for k,a in pairs]),c.bias,c.cal_loss,c.cal_null,parents,c.kind)
        charts.append(nc);chart_map[c.id]=nc.id
    proxy=SemanticGenome(schema,pin,mock_genes,charts,(),routing=False)
    rng=np.random.default_rng(1523);extended=[]
    for store,bindings in worlds:
        anchors={k:np.pad(v,(0,128-len(v))) for k,v in zip(store.ids,store.vectors)}
        bs=[]
        for b in bindings:
            names=tuple(f"{b.event}:extra:{i}" for i in range(20))
            anchors.update(zip(names,rng.normal(size=(20,128))))
            bs.append(RoleBinding(b.event,store.world,schema.roles,b.anchors+names))
        extended.append((AnchorStore(store.world,anchors),tuple(bs)))
    return proxy,extended,chart_map


def timing(model,worlds,resident,full):
    a,dots,genes,features=kernel(model,worlds,resident)
    b,dense_dots,dense_genes,dense_features=kernel(model,worlds,full)
    index=[full.index(c) for c in resident]
    np.testing.assert_array_equal(a,b[:,index,:])
    samples={0:[],1:[]}
    for i in range(5):
        for j in (0,1) if i%2==0 else (1,0):
            t=time.perf_counter_ns()
            v,*_=kernel(model,worlds,resident if j==0 else full)
            samples[j].append(time.perf_counter_ns()-t)
            np.testing.assert_array_equal(v,a if j==0 else b)
    sparse=int(np.median(samples[0]));dense=int(np.median(samples[1]))
    return dict(events=len(a),roles=len(model.schema.roles),pairs=model.schema.count,
                resident_charts=len(resident),archive_charts=len(full),resident_pairs=dots,archive_pairs=dense_dots,
                resident_genes=genes,archive_genes=dense_genes,resident_features=features,archive_features=dense_features,
                resident_ns=sparse,archive_ns=dense,speed_ratio=dense/sparse,
                resident_samples=samples[0],archive_samples=samples[1],exact_selected_predictions=True),a


def run(seed,dir):
    blob=(Path(dir)/f"{seed}-final.json").read_bytes();env=json.loads(blob)
    model=restore(blob,expected_digest=env["sha256"],role_snapshot=env["payload"]["pin"])
    g=Generator(seed+9000);worlds=[g.world("A",n=80,cue=False)[:2] for _ in range(5)]
    full=tuple(c.id for c in model.charts);resident=(full[0],full[3])
    original,a=timing(model,worlds,resident,full)
    proxy,ext,mapping=extend(model,worlds)
    extension,b=timing(proxy,ext,tuple(mapping[k] for k in resident),tuple(mapping[k] for k in full))
    # Reordering module IDs can change summation order at ulp scale.
    np.testing.assert_allclose(a,b,rtol=2e-14,atol=2e-14)
    return dict(seed=seed,payload=numeric_payload(model),original=original,explicit_extension=extension,
                max_extension_prediction_difference=float(np.max(np.abs(a-b))))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir",required=True);a=p.parse_args()
    trials=[run(s,a.checkpoint_dir) for s in SEEDS]
    Path(a.out).write_text(json.dumps(dict(schema="rfc15-resident-scale-v1",trials=trials),indent=2,allow_nan=False))
    print(json.dumps(trials,indent=2))
