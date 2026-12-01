"""Lossless compatibility for official-agent role JSON; substantive checks remain."""
import copy
import json
import re
from .reliability import ResponseFormatError

REVISION='official-agent-format-2'

def parse_object(text):
    text=text.strip()
    try:value=json.loads(text)
    except ValueError:
        fences=re.findall(r'```(?:json)?\s*\n(.*?)```',text,re.S|re.I)
        if len(fences)!=1:raise ResponseFormatError('Return a single unambiguous JSON object') from None
        try:value=json.loads(fences[0])
        except ValueError:raise ResponseFormatError('The fenced JSON is incomplete or invalid') from None
        # Do not select one of several complete objects or JSON blocks.
        outside=text.replace(re.search(r'```(?:json)?\s*\n.*?```',text,re.S|re.I).group(),'',1)
        if '{' in outside or '}' in outside:raise ResponseFormatError('Ambiguous extra JSON outside the result')
    if isinstance(value,str):
        try:value=json.loads(value)
        except ValueError:raise ResponseFormatError('JSON string must contain a complete object') from None
    if not isinstance(value,dict):raise ResponseFormatError('Final response must be an object')
    return value

def normalize(role,payload,answer):
    if not isinstance(answer,dict):raise ResponseFormatError('Role response must be an object')
    result=copy.deepcopy(answer);changes=[]
    def note(value):changes.append(value)
    if role=='actor':
        if 'code' not in result:
            aliases=[k for k in ['python_code','script'] if isinstance(result.get(k),str)]
            if len(aliases)==1:result['code']=result[aliases[0]];note(aliases[0]+' -> code')
        if 'code' in result and any(isinstance(result.get(k),str) and result[k]!=result['code'] for k in ['python_code','script']):
            raise ResponseFormatError('Conflicting Actor code fields')
        code=result.get('code')
        if isinstance(code,str) and re.fullmatch(r'\s*```(?:python|py)?\s*\n.*?```\s*',code,re.S|re.I):
            result['code']=code.split('\n',1)[1].rsplit('```',1)[0];note('unwrap Python fence; body unchanged')
        for k,v in [('used_skills',[]),('summary','')]:
            if k not in result:result[k]=v;note('default non-scoring metadata '+k)
        if isinstance(result.get('used_skills'),str):result['used_skills']=[result['used_skills']] if result['used_skills'] else [];note('used_skills string -> array')
        allowed={'code','used_skills','summary'}
    elif role=='plan':
        if isinstance(result.get('queries'),str):result['queries']=[result['queries']];note('queries string -> array')
        allowed={'queries'}
    elif role=='evolver':
        allowed={'inspect_views'} if 'inspect_views' in result and 'feedback' not in result and 'lesson' not in result else {'feedback','lesson','continue','queries'}
        if result.get('continue') in ('true','false'):
            result['continue']=result['continue']=='true';note('continue string -> boolean')
        if isinstance(result.get('queries'),str):result['queries']=[result['queries']];note('queries string -> array')
        if not payload.get('autonomous'):allowed-={'continue','queries'}
    else:
        # Never rewrite a validate decision into an adoption/update decision.
        allowed=None
    if allowed is not None:
        extra=sorted(set(result)-allowed)
        if extra:result={k:v for k,v in result.items() if k in allowed};note('ignore extra metadata: '+','.join(extra))
    return result,changes
