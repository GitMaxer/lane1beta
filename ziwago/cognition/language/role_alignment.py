"""Induce role transport from paired sensory sequences, without answer IDs.

Only the phase residual uses these coordinates. A map knows the stable markers
of two realizations and a bijection of their variable sites, never the fillers.
The original coordinate map handles individual sites. The span map below
learns separators and transports complete sequences, including unseen lengths.
"""
from __future__ import annotations


def _template(rows):
    if not rows[0] or any(len(x) != len(rows[0]) for x in rows):
        raise ValueError("Unaligned realizations within a form")
    template, slots = [], {}
    for i, col in enumerate(zip(*rows, strict=True)):
        if len(set(col)) == 1:
            template.append(col[0])
        else:
            if col in slots:
                raise ValueError("Roles co-vary indistinguishably")
            slots[col] = i
            template.append(None)
    return template, slots


def fit_alignment(pairs):
    """Fit on two views of each event. No names, questions or answers stored."""
    pairs = list(pairs)
    if len(pairs) < 2:
        raise ValueError("Need more than one paired event")
    ref, source = zip(*pairs, strict=True)
    reference, dest = _template(ref)
    alternate, orig = _template(source)
    if not dest or orig.keys() != dest.keys():
        raise ValueError("Roles must transport bijectively across paired inputs")
    return validate_alignment(dict(reference=reference, alternate=alternate,
                                   permutation=[orig[col] for col in dest]))


def _shared(ref, alt):
    # Stable sites observed once in BOTH templates can carry new values too.
    return {i: alt.index(x) for i,x in enumerate(ref)
            if x is not None and ref.count(x) == alt.count(x) == 1}


def validate_alignment(mapping):
    if not isinstance(mapping,dict) or set(mapping) != {"reference","alternate","permutation"}:
        raise ValueError("Invalid role map")
    ref, alt, perm = (mapping[k] for k in ("reference","alternate","permutation"))
    if (not all(isinstance(x,list) and x for x in (ref,alt,perm))
            or any(t is not None and (type(t) is not int or t < 0) for t in ref+alt)
            or any(type(i) is not int for i in perm)
            or len(perm) != ref.count(None)
            or sorted(perm) != [i for i,t in enumerate(alt) if t is None]):
        raise ValueError("Invalid role permutation")
    if (alt[-1] is None or alt[-1] != ref[-1]
            or alt.count(alt[-1]) != 1 or ref.count(ref[-1]) != 1):
        raise ValueError("Missing or ambiguous shared boundary")
    if not any(t is not None and t not in ref for t in alt):
        raise ValueError("No distinctive form marker")
    return {k:list(v) for k,v in mapping.items()}


def align_tokens(ids, mapping):
    """Express the first event in reference order and leave the tail intact.

    Use the learned boundary and distinctive markers, not an absolute offset
    from the beginning of a question. Shared leading material may be omitted.
    Unknown or incomplete events keep their original sensory sequence.
    """
    ids = list(ids)
    ref, alt, perm = (mapping[k] for k in ("reference","alternate","permutation"))
    try:
        end = ids.index(alt[-1]) + 1
    except ValueError:
        return ids
    skip = len(alt) - end
    shared = _shared(ref,alt)
    if skip < 0 or any(shared.get(i) != i for i in range(skip)):
        return ids
    mutable = set(shared.values()) | set(perm)
    if any(ids[i-skip] != alt[i] for i in range(skip,len(alt)) if i not in mutable):
        return ids
    # Prefer pass-through over guessing when two realizations can both match.
    if end == len(ref) and all(t is None or i in shared or t == ids[i]
                               for i,t in enumerate(ref)):
        return ids
    transfer = dict(shared)
    transfer.update(zip((i for i,t in enumerate(ref) if t is None), perm, strict=True))
    return [ids[transfer[i]-skip] if i in transfer else ref[i]
            for i in range(skip,len(ref))] + ids[end:]


def validate_context_sites(mapping, sites):
    """Only uniquely copied reference sites can vary outside the role slots."""
    ref,alt=mapping["reference"],mapping["alternate"]
    allowed=set(_shared(ref,alt).values())-{len(alt)-1}
    if (not isinstance(sites,list) or not sites or any(type(i)!=int for i in sites)
            or sites!=sorted(set(sites)) or not set(sites)<=allowed):
        raise ValueError("Invalid shared event coordinates")
    return list(sites)


def fit_context_sites(mapping, pairs):
    """Learn which copied context sites vary in both views of the same event.

    The old permutation and all directional markers remain fixed. A changed
    coordinate must have exactly the same filler in both views. The extra
    observations contain only event inputs, never questions or targets.
    """
    fixed=validate_alignment(mapping)
    observed=fit_alignment(pairs)
    ref,alt=fixed["reference"],fixed["alternate"]
    shared=_shared(ref,alt)
    if len(ref)!=len(observed["reference"]) or len(alt)!=len(observed["alternate"]):
        raise ValueError("Context calibration requires aligned event coordinates")
    sites=[shared[i] for i in shared if observed["reference"][i] is None]
    sites=validate_context_sites(fixed,sorted(sites))
    expected=dict(zip((i for i,t in enumerate(ref) if t is None),fixed["permutation"],strict=True))
    expected.update((i,j) for i,j in shared.items() if j in sites)
    if (observed["reference"]!=[None if i in expected else t for i,t in enumerate(ref)]
            or observed["alternate"]!=[None if j in sites else t for j,t in enumerate(alt)]
            or observed["permutation"]!=[expected[i] for i in sorted(expected)]):
        raise ValueError("Changed a marker, role or identity across views")
    return sites


def paired_query(ids, phase):
    """Canonicalize one fully recognized event before both sensory pathways.

    Unlike residual-only transport, a change here affects the address used
    for retrieval. Require every invariant marker. Only independently
    calibrated shared sites may vary. Unknown frames pass through.
    """
    tokens = list(ids)
    if not isinstance(phase, dict) or "alignment" not in phase:
        raise ValueError("Paired input requires an independently fitted alignment")
    mapping = validate_alignment(phase["alignment"])
    alt = mapping["alternate"]
    mutable=validate_context_sites(mapping, phase["context_sites"]) if "context_sites" in phase else ()
    if len(tokens) < len(alt) or any(t is not None and i not in mutable and t != tokens[i]
                                     for i,t in enumerate(alt)):
        return tokens
    return align_tokens(tokens, mapping)


def _infer_form(rows):
    """Find invariant anchors without assuming equal-length examples."""
    common = set.intersection(*(set(row) for row in rows))
    if not common or any(row[-1] != rows[0][-1] for row in rows):
        raise ValueError("Missing common event boundary")
    result = []
    for row in rows:
        form, fillers = [], []
        seen = set()
        for token in row:
            if token in common:
                if token in seen:
                    raise ValueError("Repeated anchor in calibration")
                seen.add(token)
                form.append(token)
            else:
                if not form or form[-1] is not None:
                    form.append(None)
                    fillers.append([])
                fillers[-1].append(token)
        if result and result[0][0] != form:
            raise ValueError("Inconsistent anchor order or missing filler")
        result.append((form,fillers))
    columns = [tuple(tuple(parts[i]) for _,parts in result)
               for i in range(form.count(None))]
    if not columns or len(set(columns))!=len(columns):
        raise ValueError("No distinguishable role spans")
    return form,columns


def validate_question_order(state):
    """A two-view sensory calibration, with no decoder or response IDs."""
    import torch
    if not isinstance(state,dict) or set(state)!={"anchors","readers","contrast"}:
        raise ValueError("Invalid question-order state")
    anchors,readers,contrast=(state[k] for k in ("anchors","readers","contrast"))
    if (not isinstance(anchors,list) or len(anchors)!=2 or anchors[0]==anchors[1]
            or any(type(i)!=int or i<0 for i in anchors)
            or not all(isinstance(t,torch.Tensor) and t.dtype==torch.float64 and t.isfinite().all()
                       for t in (readers,contrast))
            or readers.shape!=(64,2) or contrast.ndim!=2 or contrast.shape[1]!=64
            or not contrast.norm() or not readers.norm(dim=0).all()):
        raise ValueError("Invalid order evidence or sensory contrast")
    return dict(anchors=list(anchors),readers=readers.detach().cpu().clone(),
                contrast=contrast.detach().cpu().clone())


def fit_question_order(core,references,pairs):
    """Calibrate two sensory populations from swaps in paired questions.

    The reference questions fix a direction in the existing phase map.
    No event participants or answer tokens enter this fit. Stationary
    tokens in the lessons supply negative examples for both populations.
    """
    import torch
    import torch.nn.functional as F
    observations=list(pairs)
    if (len(references)!=2 or not references[0] or len(references[0])!=len(references[1])
            or len(observations)<2):
        raise ValueError("Need aligned reference questions and multiple reformulations")
    forms=set()
    vocab=set()
    anchors=None
    for left,right in observations:
        if len(left)!=len(right):
            raise ValueError("Unaligned question pair")
        moving=[(x,y) for x,y in zip(left,right) if x!=y]
        if (len(moving)!=2 or moving[0]!=moving[1][::-1]
                or any(left.count(i)!=1 for i in moving[0])
                or (anchors is not None and anchors!=moving[0])):
            raise ValueError("Expected a consistent exchange of two unique sensory markers")
        anchors=moving[0]
        forms.add(tuple(left))
        vocab.update(left)
    if len(forms)<2:
        raise ValueError("Need distinct question contexts")

    def vectors(tokens):
        v=torch.stack([core.get_vec64(int(i)) for i in tokens]).detach().cpu().double()
        if v.ndim!=2 or v.shape[1]!=64 or not v.isfinite().all() or not v.norm(dim=1).all():
            raise ValueError("Invalid question vectors")
        return F.normalize(v,dim=1)

    ids=sorted(vocab)
    x=vectors(ids)
    y=torch.tensor([[i==a for a in anchors] for i in ids],dtype=x.dtype)
    readers=torch.linalg.pinv(x)@y
    if not torch.allclose(x@readers,y):
        raise ValueError("The changing sensory populations cannot be separated")
    contrast=(vectors(references[0])-vectors(references[1]))/2
    return validate_question_order(dict(anchors=list(anchors),readers=readers,contrast=contrast))


def question_phase(ids,vectors,phase):
    """Read temporal order only in a recognized event and supported question.

    Opposite lead/lag evidence cancels. Its signed fraction modulates an
    existing sensory contrast, leaving the native CA3 query, tokens, event
    vectors and decoder untouched. No predicted tokens enter here.
    """
    import torch
    import torch.nn.functional as F
    ref=phase["alignment"]["reference"]
    n=len(ref)
    state=phase["question_order"]
    shared=_shared(ref,phase["alignment"]["alternate"])
    context=phase.get("context_sites",())
    if (len(ids)<=n or any(t is not None and ids[i]!=t and shared.get(i) not in context
                           for i,t in enumerate(ref))
            or any(ids[n:].count(i)!=1 for i in state["anchors"])):
        return vectors
    q=F.normalize(vectors[n:].double(),dim=1)@state["readers"].to(vectors.device)
    # Each current response meets only the preceding responses of the
    # opposite population. Bound the evidence by total directed mass.
    prior=q.cumsum(0)-q
    flow=prior*q.flip(1)
    mass=flow.abs().sum()
    if not mass:
        return vectors
    order=(flow[:,0].sum()-flow[:,1].sum())/mass
    center=phase["center"][n:].to(q)
    tail=center+order*state["contrast"].to(q)
    return torch.cat((vectors[:n],tail.to(vectors)))


def validate_span_alignment(mapping):
    if not isinstance(mapping,dict) or set(mapping)!={"source","destination","slots"}:
        raise ValueError("Malformed span alignment")
    src,dst,slots=(mapping[k] for k in ("source","destination","slots"))
    if not all(isinstance(v,list) and v for v in (src,dst,slots)):
        raise ValueError("Missing frame or assignment")
    for form in (src,dst):
        markers=[v for v in form if v is not None]
        if (form[-1] is None or any(type(v) is not int or v<0 for v in markers)
                or len(set(markers))!=len(markers) or form.count(None)!=len(slots)
                or any(a is None and b is None for a,b in zip(form,form[1:]))):
            raise ValueError("Invalid span markers")
    if (src[-1]!=dst[-1] or not set(src)-set(dst)
            or any(type(i) is not int for i in slots) or sorted(slots)!=list(range(len(slots)))):
        raise ValueError("Indistinguishable frames or invalid role correspondence")
    return {k:list(v) for k,v in mapping.items()}


def fit_span_alignment(pairs):
    pairs=list(pairs)
    if len(pairs)<2 or any(len(p)!=2 or not all(p) for p in pairs):
        raise ValueError("Expected complete paired examples")
    ref,alt=zip(*pairs,strict=True)
    dst,left=_infer_form(ref)
    src,right=_infer_form(alt)
    if set(left)!=set(right):
        raise ValueError("No unique correspondence between role spans")
    return validate_span_alignment(dict(source=src,destination=dst,
                                        slots=[right.index(column) for column in left]))


def _segments(event,form,markers):
    pos=0
    parts=[]
    for token in form:
        if token is None:
            start=pos
            while pos<len(event) and event[pos] not in markers:
                pos+=1
            if pos==start:
                return None
            parts.append(event[start:pos])
        elif pos>=len(event) or token!=event[pos]:
            return None
        else:
            pos+=1
    return parts if pos==len(event) else None


def align_spans(ids,mapping):
    """Keep unknown or ambiguous events intact. Never scan the question for fillers."""
    ids=list(ids)
    src,dst=mapping["source"],mapping["destination"]
    try:
        end=ids.index(src[-1])+1
    except ValueError:
        return ids
    markers=(set(src)|set(dst))-{None}
    parts=_segments(ids[:end],src,markers)
    if parts is None:
        return ids
    result=[]
    indices=iter(mapping["slots"])
    for token in dst:
        if token is None:
            result.extend(parts[next(indices)])
        else:
            result.append(token)
    return result+ids[end:]


def transport_event(ids,maps,*,alignment=None):
    """Evaluate every learned realization on the original BPE, never chain maps."""
    original=list(ids)
    candidates=[v for m in maps if (v:=align_spans(original,m))!=original]
    if alignment is not None:
        single=align_tokens(original,alignment)
        if single!=original:
            candidates.append(single)
    return candidates[0] if len(candidates)==1 else original


def _reference_slots(ids,mapping):
    dst=mapping["destination"]
    try:
        end=ids.index(dst[-1])+1
    except ValueError:
        return None
    return _segments(ids[:end],dst,(set(mapping["source"])|set(dst))-{None})


def fit_span_widths(reference_ids,maps):
    """Lengths of the reference phase sites, from TRAIN prompts only."""
    layouts=[set() for _ in maps]
    for ids in reference_ids:
        matches=[(j,slots) for j,m in enumerate(maps)
                 if (slots:=_reference_slots(ids,m)) is not None]
        if len(matches)!=1:
            raise ValueError("Calibration requires one reference frame per prompt")
        j,slots=matches[0]
        layouts[j].add(tuple(map(len,slots)))
    if any(len(group)!=1 for group in layouts):
        raise ValueError("No unique reference widths for a phase frame")
    return [list(next(iter(group))) for group in layouts]


def align_span_vectors(ids,vectors,maps,widths):
    """Pool within a role, never across its boundary or into the question."""
    import torch
    from torch.nn import functional as F
    matches=[(j,slots) for j,m in enumerate(maps)
             if (slots:=_reference_slots(ids,m)) is not None]
    if len(matches)!=1:
        return vectors
    j,slots=matches[0]
    if list(map(len,slots))==widths[j]:
        return vectors
    result=[]
    start=slot=0
    for marker in maps[j]["destination"]:
        if marker is not None:
            result.append(vectors[start:start+1])
            start+=1
            continue
        n=len(slots[slot])
        block=vectors[start:start+n]
        size=widths[j][slot]
        if n!=size:
            block=F.adaptive_avg_pool1d(block.T.unsqueeze(0),size).squeeze(0).T
            if (block.norm(dim=-1)==0).any():
                return vectors
        result.append(block)
        start+=n
        slot+=1
    return torch.cat([*result,vectors[start:]],dim=0)
