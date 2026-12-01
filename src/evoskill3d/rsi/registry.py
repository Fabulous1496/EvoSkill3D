"""Shared skill nodes; tree hierarchy and untyped associations, not execution plans."""
import ast
import copy
import math
import re
from pathlib import Path

from .store import atomic, digest, identifier, read, write_new

DOMAINS = {
    'S1': 'Parameters and dimensions / 参数尺寸',
    'S2': 'Local geometry / 局部几何',
    'S3': 'Structural assembly / 结构装配',
    'S4': 'Procedural patterns / 程序化模式',
    'S5': 'Spatial layout / 空间布局',
}


def seed_bundle():
    from .foundation import FOUNDATION
    return dict(schema_version='rsi-bundle-0.1', parent=None, tools=copy.deepcopy(FOUNDATION), edges=[],
                skills={k: dict(skill_id=k, home_library=k, parent_id=None,
                    kind='category', title=v, method='', conditions='', counterexamples='',
                    code='', dependencies=[], evidence_refs=[]) for k, v in DOMAINS.items()})


def validate(bundle):
    if set(bundle) != {'schema_version', 'parent', 'tools', 'skills', 'edges'}:
        raise ValueError('Unknown bundle fields')
    if bundle['schema_version'] != 'rsi-bundle-0.1':
        raise ValueError('Unknown bundle schema')
    skills, tools = bundle['skills'], bundle['tools']
    if not isinstance(skills, dict) or not isinstance(tools, dict):
        raise ValueError('Nodes must be keyed by ID')
    if len(skills) > 2000 or len(tools) > 1000 or len(bundle['edges']) > 20000:
        raise ValueError('Bundle capacity exceeded')
    if set(skills) & set(tools):
        raise ValueError('Duplicate tool/skill ID')
    for domain in DOMAINS:
        root = skills.get(domain, {})
        if root.get('kind') != 'category' or root.get('parent_id') is not None or root.get('home_library') != domain:
            raise ValueError('Exactly five fixed category roots required')
    all_nodes = {**skills, **tools}
    for key, node in all_nodes.items():
        identifier(key)
        code = node.get('code', '')
        if not isinstance(code, str) or len(code) > 100000:
            raise ValueError('Invalid code budget')
        ast.parse(code)  # Syntax only: imports and execution stay in the sandbox.
        deps = node.get('dependencies', [])
        if not isinstance(deps, list) or len(set(deps)) != len(deps) or any(d not in all_nodes for d in deps):
            raise ValueError('Dangling or duplicate dependency')
        if key not in skills:
            if set(node) != {'code', 'dependencies'}:
                raise ValueError('Tool fields must be code and dependencies')
            continue
        required = {'skill_id', 'home_library', 'parent_id', 'kind', 'title', 'method',
                    'conditions', 'counterexamples', 'code', 'dependencies', 'evidence_refs'}
        if set(node) != required or node['skill_id'] != key:
            raise ValueError('Invalid skill schema')
        if any(not isinstance(node[k], str) or len(node[k]) > 16000
               for k in ['title', 'method', 'conditions', 'counterexamples']):
            raise ValueError('Invalid skill text')
        if not isinstance(node['evidence_refs'], list) or any(not isinstance(x, str) for x in node['evidence_refs']):
            raise ValueError('Invalid evidence references')
        if key in DOMAINS:
            if code or deps:
                raise ValueError('Category roots cannot execute code')
            continue
        if node['kind'] != 'skill' or node['home_library'] not in DOMAINS:
            raise ValueError('Unknown skill category')
        parent = node['parent_id']
        if parent not in skills or skills[parent]['home_library'] != node['home_library']:
            raise ValueError('Tree parent must be in the same library')
        seen, at = set(), key
        while at not in DOMAINS:
            if at in seen:
                raise ValueError('Tree cycle')
            seen.add(at)
            at = skills[at]['parent_id']
    visiting, visited = set(), set()
    def visit(key):
        if key in visiting:
            raise ValueError('Code dependency cycle')
        if key in visited:
            return
        visiting.add(key)
        for dep in all_nodes[key].get('dependencies', []):
            visit(dep)
        visiting.remove(key)
        visited.add(key)
    for key in all_nodes:
        visit(key)
    seen = set()
    for edge in bundle['edges']:
        if set(edge) != {'endpoints', 'weight', 'provenance_refs', 'node_version_refs'}:
            raise ValueError('Only generic association fields are supported')
        a, b = edge['endpoints']
        pair = tuple(sorted((a, b)))
        if a == b or a not in all_nodes or b not in all_nodes or pair in seen:
            raise ValueError('Invalid/duplicate graph association')
        seen.add(pair)
        weight = edge['weight']
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError('Invalid association weight')
        if not isinstance(edge['provenance_refs'], list) or not edge['provenance_refs']:
            raise ValueError('Association provenance required')
        if edge['node_version_refs'] != {a: digest(all_nodes[a]), b: digest(all_nodes[b])}:
            raise ValueError('Association evidence refers to a different node version')
    return bundle


def tokens(text):
    # Deterministic English terms and Chinese characters/bigrams; no model downloads.
    words = re.findall(r'[a-z0-9_]+|[\u4e00-\u9fff]', text.lower())
    return set(words) | {a+b for a, b in zip(words, words[1:]) if len(a) == len(b) == 1}


def retrieve(bundle, queries, entries=2, hops=None, limit=12, max_chars=48000, access=None):
    validate(bundle)
    from .access import visible_bundle
    bundle, receipt = visible_bundle(bundle, access)
    hops = receipt["policy"]["expansion_hops"] if hops is None else min(hops, receipt["policy"]["expansion_hops"])
    skills = bundle['skills']
    ranking = {}
    for query in queries:
        q = tokens(query)
        scores = []
        for key, node in skills.items():
            if node['kind'] == 'category':
                continue
            t = tokens(' '.join(node[k] for k in ['title', 'method', 'conditions']))
            score = len(q & t) / max(1, len(q | t))
            if score:
                scores.append((score, key))
        for score, key in sorted(scores, key=lambda x: (-x[0], x[1]))[:entries]:
            ranking[key] = max(score, ranking.get(key, 0))
    # Empty seed trees still expose their definitions; they invent no learned skills.
    nodes={**skills,**bundle['tools']}
    adjacency = {key: [] for key in nodes}
    for key, node in skills.items():
        if node['parent_id'] is not None:
            adjacency[key].append((node['parent_id'], .5))
            adjacency[node['parent_id']].append((key, .5))
    for key,node in nodes.items():
        for dependency in node.get('dependencies',[]):
            adjacency[key].append((dependency,.5))
            adjacency[dependency].append((key,.5))
    for edge in bundle['edges']:
        a, b = edge['endpoints']
        adjacency[a].append((b, edge['weight']))
        adjacency[b].append((a, edge['weight']))
    for _ in range(hops):
        expanded = dict(ranking)
        for key, score in ranking.items():
            for neighbor, weight in adjacency[key]:
                expanded[neighbor] = max(expanded.get(neighbor, 0), score * weight * .8)
        ranking = expanded
    selected = sorted(ranking, key=lambda k: (-ranking[k], k))[:limit]
    nodes = {**skills, **bundle['tools']}
    closure = set()
    def include(key):
        if key not in closure:
            closure.add(key)
            for dep in nodes[key].get('dependencies', []):
                include(dep)
    for key in selected:
        include(key)
    # Shared primitives are available even before any task-specific skill is learned.
    from .foundation import FOUNDATION
    for key in FOUNDATION:
        if key in bundle['tools']:include(key)
    context = dict(domains={k: v for k, v in DOMAINS.items() if k in skills}, selected=selected,
                   skills={k: skills[k] for k in sorted(closure) if k in skills},
                   tools={k: bundle['tools'][k] for k in sorted(closure) if k in bundle['tools']},
                   edges=[e for e in bundle['edges'] if set(e['endpoints']) <= closure])
    from .store import encoded
    if len(encoded(context).decode()) > max_chars:
        raise ValueError('Skill context exceeds budget; dependencies are not truncated')
    return context


class Registry:
    def __init__(self, root):
        self.root = Path(root)

    def put(self, bundle):
        validate(bundle)
        key = digest(bundle)
        path = self.root / 'bundles' / (key + '.json')
        if not path.exists():
            write_new(path, bundle)
        elif read(path) != bundle:
            raise ValueError('Immutable bundle was modified')
        return key

    def get(self, key=None):
        key = key or read(self.root / 'current.json')['bundle']
        bundle = read(self.root / 'bundles' / (identifier(key) + '.json'))
        if digest(bundle) != key:
            raise ValueError('Bundle hash mismatch')
        return validate(bundle)

    def initialize(self):
        if (self.root / 'current.json').exists():
            return digest(self.get())
        key = self.put(seed_bundle())
        write_new(self.root / 'current.json', dict(bundle=key))
        return key

    def candidate(self, parent, proposal, evidence_refs):
        if set(proposal) - {'upsert_skills', 'remove_skills', 'tools', 'remove_tools', 'edges'}:
            raise ValueError('Patch cannot change controller, scoring or budget')
        bundle = copy.deepcopy(self.get(parent))
        bundle['parent'] = parent
        for key in proposal.get('remove_skills', []):
            if key in DOMAINS:
                raise ValueError('Cannot remove category root')
            del bundle['skills'][key]
        for node in proposal.get('upsert_skills', []):
            if node['skill_id'] in DOMAINS:
                raise ValueError('Cannot replace category definition')
            if not node['evidence_refs'] or not set(node['evidence_refs']) <= set(evidence_refs):
                raise ValueError('Unknown skill evidence')
            bundle['skills'][node['skill_id']] = node
        bundle['tools'].update(proposal.get('tools', {}))
        for key in proposal.get('remove_tools', []):
            del bundle['tools'][key]
        # Explicit replacement prevents quietly inheriting stale evidence after edits.
        if 'edges' in proposal:
            edges = copy.deepcopy(proposal['edges'])
            for edge in edges:
                if set(edge) - {'endpoints', 'weight', 'provenance_refs'}:
                    raise ValueError('Model proposes associations; controller binds node versions')
                if not set(edge['provenance_refs']) <= set(evidence_refs) | {'content_prior'}:
                    raise ValueError('Unknown association evidence')
                edge['node_version_refs'] = {k: digest({**bundle['skills'],**bundle['tools']}[k]) for k in edge['endpoints']}
            bundle['edges'] = edges
        return self.put(bundle)

    def publish(self, candidate, expected_parent, *, evidence=None, decision=None):
        """Controller-internal publication with explicit training or legacy dev evidence."""
        import fcntl
        bound = evidence and evidence.get('parent') == expected_parent and evidence.get('candidate') == candidate
        training = bound and evidence.get('kind') == 'training_experiences' and evidence.get('train_manifest') and evidence.get('experience_refs')
        legacy_dev = bound and evidence.get('score_hashes') and evidence.get('dev_manifest')
        if not (training or legacy_dev):
            raise ValueError('Publication requires independent paired validation evidence')
        if not decision or decision.get('decision') != 'accept' or not decision.get('reason'):
            raise ValueError('Publication requires an Evolver acceptance decision')
        with (self.root / '.publish.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if read(self.root / 'current.json')['bundle'] != expected_parent:
                raise ValueError('Stale parent; publication refused')
            if self.get(candidate)['parent'] != expected_parent:
                raise ValueError('Candidate parent mismatch')
            receipt = dict(parent=expected_parent,candidate=candidate,evidence=evidence,decision=decision)
            path = self.root/'publications'/(digest(receipt)+'.json')
            if not path.exists():write_new(path,receipt)
            atomic(self.root / 'current.json', dict(bundle=candidate))
