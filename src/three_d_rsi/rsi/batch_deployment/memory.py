"""Bounded views of immutable memory; no truncation of executable nodes."""
import boot
from three_d_rsi.rsi.store import encoded, digest, write_new
from three_d_rsi.rsi.registry import DOMAINS, validate
from three_d_rsi.rsi.foundation import FOUNDATION


def context(bundle, queries):
    nodes = {**bundle['skills'], **bundle['tools']}
    if not isinstance(queries, list) or any(k not in nodes for k in queries):
        raise ValueError('Select exact existing node IDs')
    ordered, seen = [], set()
    def include(key):
        if key in seen: return
        seen.add(key)
        node = nodes[key]
        if node.get('parent_id'): include(node['parent_id'])
        for dep in node.get('dependencies', []): include(dep)
    for key in list(FOUNDATION)+queries:
        if key in nodes: include(key)
    visited=set()
    def order(key):
        if key in visited: return
        for dep in nodes[key].get('dependencies',[]): order(dep)
        visited.add(key);ordered.append(key)
    for key in sorted(seen): order(key)
    result = dict(domains=DOMAINS, selected=queries, execution_order=ordered,
        skills={k: bundle['skills'][k] for k in ordered if k in bundle['skills']},
        tools={k: bundle['tools'][k] for k in ordered if k in bundle['tools']},
        edges=[e for e in bundle['edges'] if set(e['endpoints']) <= seen])
    if len(encoded(result)) > boot.POLICY['selected_context_utf8_bytes']:
        raise ValueError('Selected complete dependency closure exceeds context budget; choose fewer seeds')
    return result


def bounded_bundle(bundle):
    validate(bundle)
    if len(encoded(bundle)) > boot.POLICY['library_utf8_bytes']:
        raise ValueError('Library exceeds active budget: merge/refine/remove redundant skills and rebind edges; preserve useful code and evidence')


def catalog(bundle):
    nodes = {**bundle['skills'], **bundle['tools']}
    return [dict(id=k, title=n.get('title', k), parent=n.get('parent_id'),
        dependencies=n.get('dependencies', []), kind=n.get('kind', 'tool'),
        # Discovery metadata only; complete text/code remain in nodes/<id>.json.
        discovery=n.get('conditions', '')[:320]) for k,n in sorted(nodes.items())]


def export(bundle, directory):
    directory.mkdir(parents=True, exist_ok=True)
    rows, page, pages = catalog(bundle), [], []
    for row in rows:
        if page and len(encoded(page+[row])) > boot.POLICY['catalog_page_utf8_bytes']:
            pages.append(page); page=[]
        page.append(row)
    if page: pages.append(page)
    for i,values in enumerate(pages): write_new(directory/f'catalog-{i:03d}.json', values)
    for key,node in {**bundle['skills'], **bundle['tools']}.items():
        write_new(directory/'nodes'/(key+'.json'), node)
    write_new(directory/'graph.json', bundle['edges'])
    write_new(directory/'index.json', dict(bundle=digest(bundle), catalog_pages=len(pages),
        tree='parent pointers in catalog; hierarchy is not a code dependency',
        graph='undirected evidence-backed associations, not causal/prerequisite labels',
        dependencies='directed executable code dependencies in nodes; host completes and orders them'))
    return dict(bundle=digest(bundle), pages=len(pages), nodes=len(rows),
        first_page=pages[0] if pages else [], graph_edges=len(bundle['edges']),
        files='/input/library/{index.json,catalog-*.json,graph.json,nodes/<id>.json}')


def preview(bundle):
    result=[]
    for row in catalog(bundle):
        if len(encoded(result+[row]))>boot.POLICY['catalog_page_utf8_bytes']: break
        result.append(row)
    return result


def neighbors(bundle, seeds, hops=2):
    """Evidence-weighted association expansion for retrieval audit, not automatic use."""
    scores = {k:1. for k in seeds}
    for _ in range(hops):
        expanded = dict(scores)
        for e in bundle['edges']:
            a,b=e['endpoints']
            for x,y in ((a,b),(b,a)):
                if x in scores: expanded[y]=max(expanded.get(y,0), scores[x]*e['weight']*.8)
        scores=expanded
    return sorted(scores, key=lambda k:(-scores[k], k))
