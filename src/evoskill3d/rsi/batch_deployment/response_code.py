"""Extract original Python text without running commands or repairing code."""
import ast
import json
import re


class SubmissionFormatError(ValueError):
    pass


def decode_dsml_calls(text):
    """Decode complete tool wrappers as text; values are never evaluated."""
    marker = r'[｜|]{1,2}DSML[｜|]{1,2}'
    calls = []
    pattern = rf'<{marker}\s+invoke\s+name="([^"]+)">\s*(.*?)</{marker}\s+invoke>'
    for match in re.finditer(pattern, text, re.S):
        params = {}
        for part in re.finditer(rf'<{marker}\s+parameter\s+name="([^"]+)"[^>]*>(.*?)</{marker}\s+parameter>', match.group(2), re.S):
            if part.group(1) in params:
                raise SubmissionFormatError('Duplicate DSML parameter')
            params[part.group(1)] = part.group(2)
        calls.append({'name': match.group(1), 'parameters': params})
    if not calls or len(calls) != len(re.findall(rf'<{marker}\s+invoke\s', text)):
        raise SubmissionFormatError('Incomplete or ambiguous DSML tool wrapper')
    return calls


def written_python(command):
    """Find literal quoted heredocs written to .py files, without shell execution."""
    pattern = r'\bcat\s+>\s*(?P<path>/work/[A-Za-z0-9_./-]+\.py)\s*<<\s*(?P<quote>[\'\"])(?P<tag>[A-Za-z_][A-Za-z0-9_]*)(?P=quote)[ \t]*\r?\n'
    result = []
    for match in re.finditer(pattern, command):
        end = re.search(r'(?m)^' + re.escape(match['tag']) + r'(?:\r?$)', command[match.end():])
        if end:
            result.append({'path': match['path'], 'code': command[match.end():match.end()+end.start()]})
    return result


def xml_blender_source(text):
    """Unwrap only recognized XML boundaries around an intact Blender program.

    A valid original Python program always wins, including strings containing
    XML. Unknown tags, tool commands and incomplete/ambiguous wrappers are not
    interpreted. The candidate must already parse; this never fixes Python.
    """
    try:
        ast.parse(text)
        return None
    except SyntaxError:
        pass
    candidates = []
    # Native gateways may append repeated XML/DSML closing tags, even on the
    # last Python line. Only a contiguous suffix of known closing tags counts;
    # validate the untouched complete prefix below, even for a single tag.
    marker = r'[｜|]{1,2}DSML[｜|]{1,2}'
    closing = rf'</(?:parameter|function|invoke|final_answer|br|body|html|output|answer|{marker}\s+(?:parameter|invoke|calls))>'
    tail = re.search(rf'{closing}(?:[ \t\r\n]*{closing})*[ \t\r\n]*\Z', text)
    if tail:
        candidates.append(text[:tail.start()])
    wrapped = re.fullmatch(r'<(?P<tag>code|python)>[ \t]*\r?\n(?P<code>.*\n)</(?P=tag)>', text, re.S)
    if wrapped:
        candidates.append(wrapped['code'])
    for candidate in candidates:
        try:
            tree = ast.parse(candidate)
        except SyntaxError:
            continue
        if any((isinstance(node, ast.Import) and any(alias.name == 'bpy' for alias in node.names))
               or (isinstance(node, ast.ImportFrom) and node.module == 'bpy')
               for node in ast.walk(tree)):
            return candidate
    return None


def extract_code(text):
    text = text.strip()
    if not text:
        raise SubmissionFormatError('Empty final answer')
    xml_code = xml_blender_source(text)
    if xml_code is not None:
        return xml_code
    if re.search(r'<[｜|]{1,2}DSML[｜|]{1,2}\s', text):
        calls = decode_dsml_calls(text)
        candidates = [item for call in calls if call['name'] == 'bash'
                      for item in written_python(call['parameters'].get('command', ''))]
        if len(candidates) == 1 and re.search(r'(?m)^\s*(?:import bpy\b|from bpy\b)', candidates[0]['code']):
            # The entire original script is preserved, including genuine bugs.
            # Neither surrounding shell commands nor analysis snippets execute.
            return candidates[0]['code']
        raise SubmissionFormatError('DSML tool text contains no unique literal Blender .py submission')
    if text.startswith('{'):
        try:
            value = json.loads(text)
        except ValueError:
            value = None
        if isinstance(value, dict) and isinstance(value.get('code'), str):
            # JSON decoding restores the exact submitted code string.
            return extract_code(value['code'])
    fences = list(re.finditer(r'```([^\r\n`]*)\r?\n(.*?)```', text, re.S))
    if fences:
        if len(fences) != 1 or fences[0].group(1).strip().lower() not in ('', 'py', 'python'):
            raise SubmissionFormatError('Need one unambiguous complete Python code block')
        code = fences[0].group(2)
        if not code.strip():
            raise SubmissionFormatError('Empty Python code block')
        return code
    if '```' in text:
        raise SubmissionFormatError('Incomplete code fence')
    # Genuine Python syntax/Blender errors remain original model failures.
    # Do not rewrite them or turn them into extra generation retries.
    return text
