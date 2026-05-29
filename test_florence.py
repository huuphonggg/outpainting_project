import torch
from transformers import PretrainedConfig, AutoProcessor, AutoModelForCausalLM

if not hasattr(PretrainedConfig, 'forced_bos_token_id'):
    PretrainedConfig.forced_bos_token_id = None

try:
    processor = AutoProcessor.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
    print("Success")
except Exception as e:
    print(f"Failed: {e}")
