"""Model-visible five-round countdown; never changes tools or request limits."""
import copy

MAX_NORMAL_ROUNDS = 5
MARKER = '[RSI_ROUND_BUDGET]'


def round_notice(used):
    if type(used) is not int or not 0 <= used < MAX_NORMAL_ROUNDS:
        raise ValueError('No model request may be prepared outside the five-round budget')
    current = used + 1
    remaining = MAX_NORMAL_ROUNDS - current
    notice = (
        f'{MARKER} CURRENT NORMAL ROUND {current}/5. '
        f'AFTER THIS RESPONSE: {remaining} normal model rounds remain. '
        'You have at most 5 normal model interactions in total. '
        '本题最多5轮正常模型交互，检索、读图、工具交互和最终代码共用这5轮；不存在第6轮。'
        'Each model response counts as one round, including a tool-only response. '
        'Multiple relevant reads may be batched into the same tool round. '
        'A continuation after tool results needs another model round. '
        'Failed API/format attempts have at most 3 error retries; they never reset the normal-round budget. '
        'The controller blocks a sixth normal request before any upstream API call. '
        'Return the entire executable Blender Python source as your final answer: '
        'no Markdown/code fences, prose, JSON wrapper, path-only answer or DSML/tool-call text. '
        'Tools remain available on every round, including round 5. '
        'The supplied RGB images and calibrated cameras are already available. '
        'The offline executor provides Blender 5.0.1; do not probe for Blender or installed packages. '
    )
    if current == 1:
        notice += ('If skills are useful, batch-read the relevant complete nodes and dependencies now. '
                   'Use the supplied Tree/Graph metadata to choose them; avoid listing the workspace. '
                   'Submit complete Python immediately if you already have enough evidence.')
    elif current == 2:
        notice += ('Prioritize constructing the complete scene. Avoid repeated image rediscovery, '
                   'package checks and optional diagnostics. You may finish before round 5.')
    elif current == 3:
        notice += ('Begin finalizing the complete reconstruction now. Use available evidence; '
                   'additional optional analysis must not displace the code submission.')
    elif current == 4:
        notice += ('SUBMISSION DUE: return complete Python in this response whenever possible. '
                   'Only ONE further model round remains. If an essential tool is needed, '
                   'batch the remaining essential work so the next response can contain the complete code.')
    else:
        notice += ('FINAL SUBMISSION DEADLINE — THIS RESPONSE IS ROUND 5/5. '
                   'Return the complete Blender Python source NOW using the evidence already available. '
                   'A tool-only response consumes the final round and leaves no model continuation to submit code. '
                   'Do not defer the implementation or promise to provide code in a later response. '
                   '第5轮必须交付完整代码；之后剩余0轮，不能等第6轮再提交。')
    return notice


def body_with_notice(body, used, engine='claude'):
    notice = round_notice(used)
    result = copy.deepcopy(body)
    if engine == 'codex':
        original = result.get('instructions') or ''
        if not isinstance(original, str):
            raise ValueError('Expected text instructions')
        result['instructions'] = original + '\n' + notice
        return result
    original = result.get('system', [])
    result['system'] = (original + '\n' + notice if isinstance(original, str)
                        else original + [{'type': 'text', 'text': notice}])
    messages = result.get('messages', [])
    if not messages or messages[-1].get('role') != 'user':
        raise ValueError('Countdown requires the latest native user/tool-result message')
    latest = messages[-1]
    content = latest.get('content', [])
    if isinstance(content, str):
        content = [{'type': 'text', 'text': content}]
    if not isinstance(content, list):
        raise ValueError('Expected native user content blocks')
    # Append after tool results, preserving native IDs, order, images and output.
    # The relay rebuilds each outgoing body; it never mutates the CLI history.
    latest['content'] = content + [{'type': 'text', 'text': notice}]
    return result
