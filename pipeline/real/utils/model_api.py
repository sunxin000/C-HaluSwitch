"""Chat Completions adapter. API credentials stay in the process environment."""
import json
import os
import time
import requests

def get_workers(kind='default', default=4):
    return max(1,int(os.getenv(kind.upper()+'_WORKERS', os.getenv('MAX_WORKERS',default))))

def get_max_workers(default=4):
    return get_workers(default=default)

def _build_disable_thinking_params():
    return json.loads(os.getenv('CHAT_EXTRA_BODY','{}'))

def complete(messages,model,temperature,max_tokens,top_p=None):
    base=os.environ['OPENAI_BASE_URL'].rstrip('/')
    model=model or os.getenv('DEFAULT_MODEL','GLM-5.2')
    body=dict(model=json.loads(os.getenv('MODEL_MAP','{}')).get(model,model),
              messages=messages,temperature=temperature,max_tokens=max_tokens)
    if top_p is not None:
        body['top_p']=top_p
    body.update(_build_disable_thinking_params())
    headers={}
    if os.getenv('OPENAI_API_KEY'):
        headers['Authorization']='Bearer '+os.environ['OPENAI_API_KEY']
    for attempt in range(4):
        try:
            response=requests.post(base+'/chat/completions',json=body,headers=headers,
                                   timeout=(10,180),allow_redirects=False)
            if response.status_code in {408,429,500,502,503,504}:
                raise requests.exceptions.ConnectionError('Temporary error')
            response.raise_for_status()
            result=response.json()['choices'][0]['message']['content']
            if isinstance(result,str) and result.strip():
                return result.strip()
        except (requests.Timeout,requests.ConnectionError,ValueError,KeyError,IndexError):
            if attempt==3:
                raise
        if attempt<3:
            time.sleep(2**attempt)
    raise RuntimeError('No text returned by the model')

def generate(prompt,model=None,temperature=0.,top_p=1.,max_tokens=1024,port=None,i=0):
    return complete([dict(role='user',content=prompt)],model,temperature,max_tokens,top_p)

def generate_with_system(system,user,model=None,temperature=0.,max_tokens=512):
    return complete([dict(role='system',content=system),dict(role='user',content=user)],
                    model,temperature,max_tokens)
