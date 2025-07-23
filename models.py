import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

model_name = "Qwen/Qwen2.5-0.5B-Instruct-AWQ"
prompt = """
A conversation between User and Assistant. The user asks a question and the Assistant solves it.
The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.
The reasoning process and answer are enclosed within <think></think> and <answer></answer> tags, respectively, i.e, <think> reasoning process here </think>
<answer> answer here </answer>
"""

def load_model(model_name, device)->tuple[Qwen2ForCausalLM, Qwen2TokenizerFast]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device)
    return model, tokenizer