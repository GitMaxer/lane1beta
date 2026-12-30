"""Typed evidence actions and separate explicit supervised action words."""
ACTIONS=('ask_identity','ask_context','choose_context','verify_relation','request_evidence')
def from_source_status(source_status,status):
    if status=='QUALIFIED':return None
    if status=='UNAVAILABLE':return None
    if status=='UNQUALIFIED_SOURCE':
        return {'unknown_identity':'ask_identity','unknown_context':'ask_context','ambiguous_context':'choose_context'}.get(source_status,'request_evidence')
    if status=='CONFLICT':return 'verify_relation'
    return 'request_evidence'
def teacher_word(query,truth_status):
    a=from_source_status(query.source_status,'UNQUALIFIED_SOURCE' if query.source_status!='witnessed' else 'CONFLICT'if truth_status=='conflict'else 'UNKNOWN')
    return {'ask_identity':'identity','ask_context':'location','choose_context':'choose','verify_relation':'verify','request_evidence':'evidence'}[a]
