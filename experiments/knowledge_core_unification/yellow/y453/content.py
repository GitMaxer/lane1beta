"""Narrow experimental numeric-fragment preservation; general Y452 separate.
No external source names, synthetic IDs, answer information or source lookup.
"""
def ids(core,token_ids,original):
    selected=[];p_strip=" .,!?;:'()[]{}"+chr(34)
    stock=original(token_ids);expected=[]
    for t in token_ids:
        piece=core.decode_token(t).strip(p_strip)
        default=len(piece)>=3 and piece.lower() not in core.CONTENT_STOP
        if default:expected.append(t)
        # Preserve numeric content discarded solely by fragment length. This
        # does not preserve general compound/Unicode fragments; Y452 addresses those.
        if default or piece.isdecimal():selected.append(t)
    if expected!=list(stock):raise ValueError('stock content policy changed')
    return selected
