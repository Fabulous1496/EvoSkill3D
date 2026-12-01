"""Official dsh adapter retaining the upstream durable six-session policy."""
import subprocess
import boot
from config import NODE,MODEL,MAX_TOKENS,SESSION_SECONDS,patches
from three_d_rsi.rsi.official_agent import OfficialAgentAdapter
class DeepSeekAdapter(OfficialAgentAdapter):
    def __init__(self,base_url,api_key):
        super().__init__(engine='claude',binary=NODE,base_url=base_url,api_key=api_key,
            model=MODEL,max_tokens=MAX_TOKENS,timeout=SESSION_SECONDS,
            reasoning_effort='high',proxy=None,rsi=True,max_requests=64)
        self.engine='deepseek';self.api_format='official-deepseek-harness-messages'
        self.harness_identity.update(engine='deepseek',version='0.2.2-rc.1',
            boundary_revision='deepseek-portable-batch-1',settings=patches(),route='direct_no_proxy')
