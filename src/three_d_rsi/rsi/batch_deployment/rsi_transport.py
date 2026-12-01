"""Lossless tool-image placement for Anthropic/OpenAI-compatible gateways."""
import copy
import hashlib
import json


def image_digests(body):
    result = []
    def visit(value):
        if isinstance(value, dict):
            if value.get('type') == 'image':
                result.append(hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest())
            else:
                for v in value.values():
                    visit(v)
        elif isinstance(value, list):
            for v in value:
                visit(v)
    visit(body.get('messages', []))
    return sorted(result)


def promote_tool_images(body):
    """Keep tool ids/text/errors intact; move images into a following user turn.

    No resizing, deletion, base64 textification, new tool or model call occurs.
    Separating the user image turn avoids gateways serializing nested images
    as a text-only OpenAI tool message. Applying this twice changes nothing.
    """
    result = copy.deepcopy(body)
    messages = []
    for message in result.get('messages', []):
        moved = []
        content = message.get('content')
        if message.get('role') == 'user' and isinstance(content, list):
            for block in content:
                if block.get('type') != 'tool_result' or not isinstance(block.get('content'), list):
                    continue
                keep = []
                for part in block['content']:
                    if part.get('type') == 'image':
                        moved.extend([dict(type='text', text='Image from tool_result ' + str(block.get('tool_use_id', ''))), part])
                    else:
                        keep.append(part)
                block['content'] = keep
        messages.append(message)
        if moved:
            messages.append(dict(role='user', content=moved))
    result['messages'] = messages
    assert image_digests(body) == image_digests(result), 'Transport must preserve every complete image'
    return result
