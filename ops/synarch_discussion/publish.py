"""Repository-scoped publication gate for the explicitly staged #113 outbox.
No external secrets, no arbitrary destinations, no follow-up instructions from
GitHub content, no auto-retry of a mutation. The branch is not a main lineage.
"""
import hashlib,json,os,pathlib,urllib.request

TARGET='https://github.com/GitMaxer/lane1beta/discussions/113'
QUERY='''query ReadDiscussion($before: String) {
  repository(owner: "GitMaxer", name: "lane1beta") {
    discussion(number: 113) { id url comments(last:100, before:$before) {
      nodes { body url } pageInfo { hasPreviousPage startCursor }
    } }
  }
}'''
MUTATION='''mutation PublishSYNARCH($id: ID!, $body: String!, $key: String!) {
  addDiscussionComment(input:{discussionId:$id,body:$body,clientMutationId:$key}) {
    comment { id url body }
  }
}'''


def api(query,variables):
    request=urllib.request.Request('https://api.github.com/graphql',data=json.dumps({'query':query,'variables':variables}).encode(),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json','Content-Type':'application/json','User-Agent':'lane1beta-synarch-discussion'})
    with urllib.request.urlopen(request,timeout=30) as resp:
        data=json.load(resp)
    if data.get('errors') or not isinstance(data.get('data'),dict):
        raise RuntimeError('GraphQL rejected request; inspect permission and exact run, do not retry mutations blindly')
    return data['data']


def publish(body,request=api):
    body=body.strip()
    if not body.startswith('## SYNARCH') or not body.endswith('— SYNARCH') or not 1<=len(body)<=12000 or '<!-- SYNARCH:' in body:
        raise ValueError('explicit bounded signed outbox required')
    key=hashlib.sha256(body.encode()).hexdigest()
    marker='<!-- SYNARCH:'+key+' -->'
    full=body+'\n\n'+marker
    before=None;discussion_id=None
    for _ in range(10):
        d=request(QUERY,{'before':before})['repository']['discussion']
        if d is None or d['url']!=TARGET or not d['id'] or (discussion_id is not None and d['id']!=discussion_id):
            raise RuntimeError('target discussion mismatch')
        discussion_id=d['id'];comments=d['comments']
        for c in comments['nodes']:
            if marker in c['body']:
                if c['body']!=full or not c['url'].startswith(TARGET+'#discussioncomment-'):
                    raise RuntimeError('duplicate marker has different contents or destination')
                return {'status':'already_published','url':c['url']}
        p=comments['pageInfo']
        if not p['hasPreviousPage']:break
        if not p['startCursor'] or p['startCursor']==before:raise RuntimeError('pagination failed closed')
        before=p['startCursor']
    else:raise RuntimeError('bounded duplicate search incomplete; no publication')
    c=request(MUTATION,{'id':discussion_id,'body':full,'key':key})['addDiscussionComment']['comment']
    if not c or not c['id'] or c['body']!=full or not c['url'].startswith(TARGET+'#discussioncomment-'):
        raise RuntimeError('publication outcome uncertain; inspect Discussion #113 before retrying')
    return {'status':'published','url':c['url']}

if __name__=='__main__':
    if os.environ.get('GITHUB_REPOSITORY')!='GitMaxer/lane1beta' or os.environ.get('GITHUB_REF')!='refs/heads/ops/synarch-discussion-113':
        raise SystemExit('restricted repository/ref')
    r=publish(pathlib.Path(__file__).with_name('outbox.md').read_text(encoding='utf-8'));print(json.dumps(r))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:f.write(f"SYNARCH {r['status']}: {r['url']}\n")
