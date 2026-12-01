"""Responses SSE normalization for single-attempt role calls (no model retries)."""
import json

def normalize_usage(raw):
    if raw is None:
        return None
    return dict(prompt_tokens=raw.get('input_tokens'),
                completion_tokens=raw.get('output_tokens'),
                total_tokens=raw.get('total_tokens'),
                prompt_tokens_details=raw.get('input_tokens_details'),
                completion_tokens_details=raw.get('output_tokens_details'))

def consume(client, request, log, usage_callback):
    chunks=[];models=set();terminal=None;usage=None;raw_usage=None;size=0
    with client.responses.create(**request) as stream:
        for event in stream:
            item=event.model_dump(mode='json')
            line=json.dumps(item,ensure_ascii=False);size+=len(line.encode())
            if size>64*1024**2:
                raise ValueError('Stream budget exceeded')
            log.write(line+'\n');log.flush()
            if event.type=='response.output_text.delta':
                chunks.append(event.delta)
            response=item.get('response')
            if isinstance(response,dict):
                if response.get('model'):models.add(response['model'])
                if response.get('usage') is not None:
                    raw_usage=response['usage'];usage=normalize_usage(raw_usage)
                    usage_callback(usage)
            if event.type in {'response.completed','response.incomplete','response.failed'}:
                terminal=response
            elif event.type=='error':
                raise RuntimeError('Responses stream reported an error')
    status=terminal.get('status') if terminal else 'stream_ended_without_terminal_response'
    text=''.join(chunks)
    if terminal:
        final_text=''.join(c.get('text','') for output in (terminal.get('output') or []) if output.get('type')=='message' for c in (output.get('content') or []) if c.get('type')=='output_text')
        if final_text:text=final_text
    return dict(text=text,finish_reason='stop' if status=='completed' else None,
                response_status=status,api_format='responses',usage=usage,raw_usage=raw_usage,
                returned_models=sorted(models),provider_error=terminal.get('error') if terminal else None)
