"""Use the same configurable gateway for the second QC model."""
from utils.model_api import complete, get_workers, _build_disable_thinking_params

ALT_KEY_MODELS = ('Qwen3.6-27B','Ling-3.0-Flash')

def altchat_get_workers(default=4):
    return get_workers('inference',default)

def is_alt_model(model):
    return model in ALT_KEY_MODELS

def altchat_generate(prompt, model=None, temperature=0., max_tokens=1024, system=None):
    messages=[dict(role='user',content=prompt)]
    if system:
        messages.insert(0,dict(role='system',content=system))
    return complete(messages,model,temperature,max_tokens)
