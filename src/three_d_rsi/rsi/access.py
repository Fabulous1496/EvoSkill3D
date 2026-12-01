"""Run-frozen retrieval ablations; never mutate the stored Skill Library."""
import copy

from .registry import DOMAINS


def policy(value=None):
    defaults = dict(disabled_trees=[], disabled_nodes=[], graph_enabled=True, expansion_hops=2)
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - set(defaults):
        raise ValueError('Unknown skill_access configuration')
    result = {**defaults, **value}
    for key in ['disabled_trees', 'disabled_nodes']:
        items = result[key]
        if (not isinstance(items, list) or any(not isinstance(x, str) for x in items)
                or len(items) != len(set(items))):
            raise ValueError(key + ' must be a list of unique IDs')
        result[key] = sorted(items)
    if set(result['disabled_trees']) - set(DOMAINS):
        raise ValueError('disabled_trees must name S1-S5')
    if type(result['graph_enabled']) is not bool:
        raise ValueError('graph_enabled must be boolean')
    if type(result['expansion_hops']) is not int or not 0 <= result['expansion_hops'] <= 8:
        raise ValueError('expansion_hops must be an integer from 0 to 8')
    return result


def visible_bundle(bundle, value=None):
    """Remove blocked subtrees and transitively dependent nodes before retrieval.

    The returned view may have fewer than five roots. It is not a registry bundle.
    Stored bundles still satisfy the five-tree schema and stay immutable.
    """
    config = policy(value)
    nodes = {**bundle['skills'], **bundle['tools']}
    unknown = set(config['disabled_nodes']) - set(nodes)
    if unknown:
        raise ValueError('Unknown disabled skill/tool IDs: ' + ', '.join(sorted(unknown)))
    blocked = {k: 'explicit_node' for k in config['disabled_nodes']}
    blocked.update({k: 'disabled_tree' for k, n in bundle['skills'].items()
                    if n['home_library'] in config['disabled_trees']})
    while True:
        added = {}
        for key, node in nodes.items():
            if key in blocked:
                continue
            if node.get('parent_id') in blocked:
                added[key] = 'blocked_parent:' + node['parent_id']
            else:
                deps = sorted(set(node.get('dependencies', [])) & set(blocked))
                if deps:
                    added[key] = 'blocked_dependency:' + deps[0]
        if not added:
            break
        blocked.update(added)
    view = copy.deepcopy(bundle)
    for field in ['skills', 'tools']:
        view[field] = {k: n for k, n in view[field].items() if k not in blocked}
    view['edges'] = [e for e in view['edges'] if not set(e['endpoints']) & set(blocked)] if config['graph_enabled'] else []
    receipt = dict(schema_version='skill-access-1', policy=config, blocked=dict(sorted(blocked.items())),
                   allowed_nodes=sorted(set(nodes) - set(blocked)))
    return view, receipt


def check_proposal(proposal, bundle, value=None):
    """Ablated runs cannot stage changes to hidden nodes or disabled trees."""
    _, receipt = visible_bundle(bundle, value)
    blocked = set(receipt['blocked'])
    config = receipt['policy']
    for node in proposal.get('upsert_skills', []):
        if (node['skill_id'] in blocked or node['home_library'] in config['disabled_trees']
                or node['parent_id'] in blocked or set(node['dependencies']) & blocked):
            raise ValueError('Candidate touches disabled skill access')
    if (set(proposal.get('remove_skills', [])) | set(proposal.get('remove_tools', [])) | set(proposal.get('tools', {}))) & blocked:
        raise ValueError('Candidate touches disabled skill access')
    for node in proposal.get('tools', {}).values():
        if set(node['dependencies']) & blocked:
            raise ValueError('Candidate depends on disabled skill access')
    if not config['graph_enabled'] and proposal.get('edges'):
        raise ValueError('Graph associations are disabled')
    for edge in proposal.get('edges', []):
        if set(edge['endpoints']) & blocked:
            raise ValueError('Candidate association touches disabled skill access')
