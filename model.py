import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

SYSTEM_PROMPT = """
A conversation between User and Assistant. The user asks a question, and the Assistant solves it.
The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. 
The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags.

Here is an example of how to reason:

Example problem:
What is 17 + 25?

<think>
To add 17 and 25, break 25 into 20 + 5.
17 + 20 = 37.
37 + 5 = 42.
Therefore the final answer is 42.
</think>

<answer>
42
</answer>

Follow this exact reasoning format for all user questions.
"""

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda"

def load_model(enable_gradient_checkpointing=True):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, 
        device_map=DEVICE,
        dtype=torch.bfloat16
    )
    
    if enable_gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    return model, tokenizer