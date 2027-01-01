"""A43 canonical rooted tree tour, no lexical content."""
def canonical_tour(heads):
    if type(heads)is not dict or not heads or any(type(i)is not int or type(j)is not int for i,j in heads.items()):raise ValueError("int graph")
    roots=[i for i,j in heads.items()if j==0]
    if len(roots)!=1 or 0 in heads or any(j!=0 and j not in heads for j in heads.values()):raise ValueError("rooted source tree")
    child={i:[]for i in heads}
    for i,j in heads.items():
        if j:child[j].append(i)
    visiting=set();sizes={};sig={}
    def calc(i):
        if i in visiting:raise ValueError("cycle")
        if i in sizes:return sizes[i],sig[i]
        visiting.add(i);nodes=[calc(j)for j in child[i]]
        visiting.remove(i);sizes[i]=1+sum(a for a,b in nodes);sig[i]=tuple(sorted(b for a,b in nodes))
        return sizes[i],sig[i]
    calc(roots[0])
    if len(sizes)!=len(heads):raise ValueError("disconnected source tree")
    order=[]
    def visit(i):
        order.append(i)
        for j in sorted(child[i],key=lambda k:(sizes[k],sig[k])):visit(j)
    visit(roots[0])
    return tuple(order),sizes
