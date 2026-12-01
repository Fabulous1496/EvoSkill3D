"""Native dsh configuration, separate from private API environment variables."""
import boot
from pathlib import Path
ROOT=boot.ROOT
TOOLS=boot.HERE
NODE=Path(boot.RUNTIME.get('node','/configure/node')).expanduser().resolve()
MODEL=boot.MODEL
MAX_TOKENS=128000
SESSION_SECONDS=3600
def patches():
    return [
        {'id': 'agent-default-model', 'config': {'provider': 'deepseek-official', 'model': MODEL, 'reasoningEffort': 'high'}},
        {'id': 'llm-deepseek', 'config': {
            'apiKeyEnv': 'DEEPSEEK_API_KEY', 'baseURL': 'http://127.0.0.1:18080',
            'thinking': 'enabled', 'reasoningEffort': 'high', 'maxTokens': MAX_TOKENS,
            'models': [{'id': MODEL, 'name': 'DeepSeek-V4.1-Flash-1017', 'contextWindow': 1048576,
                        'maxTokens': MAX_TOKENS, 'inputModalities': ['text', 'image']}],
            'streamIdleTimeoutMs': 900000, 'retryPolicy': {'mode': 'normal', 'maxRetries': 0}}},
        {'id': 'session-log-deepseek', 'config': {'enabled': False}},
        # UI-only inference, external web access and subagents are absent from the prior protocol.
        *[{'id': name, 'disabled': True} for name in ['session-title-llm', 'session-telemetry-otel',
            'tool-web', 'tool-subagent', 'tool-subagent-fork', 'tool-subagent-control']],
    ]
