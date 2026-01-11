import torch
from model import *
from utils import *
from dataset import loader
import torch.nn.functional as F
from transformers import GenerationConfig
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast

def group_advantages(returns: torch.Tensor, batch_size: int, rollouts_per_sample: int, eps: float = 1e-8) -> torch.Tensor:
    group = returns.view(batch_size, rollouts_per_sample)
    group_mean = group.mean(dim=1, keepdim=True)
    group_std = group.std(dim=1, keepdim=True)

    advantages = (group - group_mean) / (group_std + eps)
    return advantages.view(-1, 1)

@torch.no_grad()
def rollout(
    model: Qwen2ForCausalLM,
    tokenizer: Qwen2TokenizerFast,
    batch: dict,
    num_rollouts_per_sample: int = 1,
    max_length: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    device: str = "cuda"
):
    model.eval()

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"]

    B = input_ids.shape[0]
    R = num_rollouts_per_sample
    total = B * R 

    input_ids = input_ids.repeat_interleave(R, dim=0)
    attention_mask = attention_mask.repeat_interleave(R, dim=0)

    generation_config = GenerationConfig(
        do_sample=True,
        top_p=top_p,
        temperature=temperature,
        max_length=max_length,
        pad_token_id=tokenizer.pad_token_id,
    )
    sequence_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        generation_config=generation_config,
    )

    # Clear CUDA cache after generation to free up memory
    torch.cuda.empty_cache()

    prompt_len = input_ids.shape[1]
    completions = tokenizer.batch_decode(
        sequence_ids[:, prompt_len:], skip_special_tokens=True
    )

    action_mask = torch.zeros_like(sequence_ids, dtype=torch.bool)
    action_mask[: prompt_len] = True
    action_mask[sequence_ids == tokenizer.pad_token_id] = False
    action_mask = action_mask[:, 1:]

    expanded_labels = []
    for lbl in labels:
        expanded_labels.extend([lbl] * R)
    
    returns = torch.zeros(total, 1, dtype=torch.float, device=device)

    for i, completion in enumerate(completions):
        oracle_answer = expanded_labels[i]
        reward, _ = extract_ra(text=completion, label=oracle_answer)
        returns[i] = reward
    
    return sequence_ids, returns, action_mask, completions

def sequence_log_probs_from_logits(logits: torch.Tensor, output_ids: torch.Tensor):
    log_prob = F.log_softmax(logits, dim=-1)
    return log_prob.gather(dim=-1, index=output_ids.unsqueeze(-1)).squeeze(-1)

def sequence_log_probs(model: Qwen2ForCausalLM, sequence_ids: torch.Tensor, attention_mask: torch.Tensor):
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids.masked_fill_(mask=(attention_mask == 0), value=1)
    output = model.forward(
        input_ids=sequence_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False
    )
    logits = output["logits"]
    log_probs = sequence_log_probs_from_logits(logits=logits[:, :-1].to(torch.float32), output_ids=sequence_ids[:, 1:])
    return log_probs

if __name__ == "__main__":
    model, tokenizer = load_model()
    batch = next(iter(loader))
    sequence_ids, returns,_ , _ = rollout(model, tokenizer, batch, num_rollouts_per_sample=2, device="cuda")
    # adv = group_advantages(returns, batch_size=4, rollouts_per_sample=5)
    attention_mask = sequence_ids != tokenizer.eos_token_id
    sequence_log_probs(model, sequence_ids, attention_mask)