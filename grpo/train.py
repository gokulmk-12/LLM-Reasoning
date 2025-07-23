import re
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from transformers import GenerationConfig
from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from models import *
import reasoning_gym
from reasoning_gym.composite import DatasetSpec

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from grpo.buffer import Experience, ReplayBuffer

prompt = """
A conversation between User and Assistant. The user asks a question and the Assistant solves it.
The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.
The reasoning process and answer are enclosed within <reasoning></reasoning> and <answer></answer> tags, respectively, i.e, <reasoning> reasoning process here </reasoning>
<answer> answer here </answer>
"""

class GRPO:
    def __init__(self, model: Qwen2ForCausalLM, tokenizer: Qwen2TokenizerFast):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.grpo_configs = {
            "seed": 42,
            "learning_rate": 3e-4,
            "kl_weight": 0.01,
            "clip_eps": 0.2,
            "temperature": 1.0,
            "n_groups": 10,
            "max_length": 1024,
            "d_size": 20_000,
            "test_size": 0.2,
            "batch_size": 2,
            "max_grad_norm": 1.0
        }

        self.model = model
        self.tokenizer = tokenizer
        self.optimzer = torch.optim.Adam(self.model.parameters(), lr=self.grpo_configs["learning_rate"])

        np.random.seed(self.grpo_configs["seed"])
        torch.manual_seed(self.grpo_configs["seed"])
    
    def generate_loader(self):
        dataset_spec = [
            DatasetSpec(name='aiw', weight=1, config={}),
            DatasetSpec(name='basic_arithmetic', weight=2, config={}),
            DatasetSpec(name='caesar_cipher', weight=1, config={}),
            DatasetSpec(name='count_primes', weight=1, config={}),
            DatasetSpec(name='count_bits', weight=1, config={}),
            DatasetSpec(name='chain_sum', weight=2, config={}),
            DatasetSpec(name='decimal_arithmetic', weight=1, config={})
        ]
        data = reasoning_gym.create_dataset('composite', size=self.grpo_configs["d_size"], seed=self.grpo_configs["seed"], datasets=dataset_spec)
        
        prompts = []
        for i, x in enumerate(data):
            line = {'id': i, 'question': x["question"], 'answer': x["answer"]}
            prompts.append(line)

        train_prompts, test_prompts = train_test_split(prompts, test_size=self.grpo_configs["test_size"])
        
        train_loader = DataLoader(
            train_prompts, batch_size=self.grpo_configs["batch_size"], shuffle=True, drop_last=True, pin_memory=False
        )
        test_loader = DataLoader(
            test_prompts, batch_size=self.grpo_configs["batch_size"], shuffle=True, drop_last=True, pin_memory=False
        )

        return train_loader, test_loader
    
    @torch.no_grad()
    def policy_rollout(self, question, target_answer):
        self.model.eval()

        chat_template = [
            {
                "role": "system",
                "content": prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ]
        chat_prompt = self.tokenizer.apply_chat_template(
            chat_template, tokenize=False, add_generation_prompt=True
        )
        model_inputs = self.tokenizer(
            [chat_prompt],
            return_tensors="pt",
            padding=True,
            padding_side="left",
            return_attention_mask=True,
        ).to(self.device)

        model_inputs["attention_mask"] = model_inputs["attention_mask"].repeat(self.grpo_configs["n_groups"], 1)
        model_inputs["input_ids"] = model_inputs["input_ids"].repeat(self.grpo_configs["n_groups"], 1)
        input_shape = model_inputs["input_ids"].shape[1]
        
        pad_token_id = tokenizer.eos_token_id
        generation_config = GenerationConfig(
            do_sample = True,
            top_p = 1.0,
            temperature = self.grpo_configs["temperature"],
            max_length = self.grpo_configs["max_length"],
            pad_token_id = pad_token_id,
        )
        sequence_ids = self.model.generate(**model_inputs, generation_config=generation_config)
        completions = self.tokenizer.batch_decode(
            sequence_ids[:, input_shape: ], skip_special_tokens=True
        )
        action_mask = torch.zeros_like(sequence_ids, dtype=torch.bool)
        action_mask[:, input_shape: ] = True
        action_mask[sequence_ids == pad_token_id] = False
        action_mask = action_mask[:, 1:]

        returns = torch.zeros(self.grpo_configs["n_groups"], 1, dtype=torch.float)
        for i, completion in enumerate(completions):
            reward = 0
            # NOTE: Check the answer
            match_answer = re.search(
                pattern=r"<answer>\s*(.*?)\s*</answer>",
                string=completion
            )
            answer = match_answer.group(1) if match_answer else None

            pattern = r"<reasoning>(.*?)</reasoning>\s*<answer>\s*(.*?)\s*</answer>"
            match_format = re.match(
                pattern=pattern,
                string=completion
            )
            format = match_format.groups() if match_format else None

            if answer is not None:
                if answer == target_answer:
                    reward += 2.0
                if format is not None:
                    reward += 1.0
            else:
                reward -= 0.5
            returns[i] = reward

            # print(f"completion: {completion}")
            # print(f"answer: {answer}")
            # print(f"Actual answer: {target_answer}")
            # print(f"format: {format}")
            # print(f"reward: {reward}")
            # print(" ")
        
        return sequence_ids, returns.to(sequence_ids.device), action_mask, completions

    def group_advantage(self, rewards:torch.Tensor):
        return (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    
    def approx_kl_divergence(self, log_probs: torch.Tensor, log_probs_ref: torch.Tensor, action_mask: torch.Tensor):
        log_ratio = log_probs_ref.float() - log_probs.float()
        if action_mask is not None:
            log_ratio = log_ratio * action_mask
        return log_ratio.exp() - log_ratio - 1
    
    def masked_mean(self, tensor: torch.Tensor, mask: torch.Tensor, dim=None):
        if mask is None:
            return tensor.mean(axis=dim)
        return (tensor * mask).sum(axis=dim) / mask.sum(axis=dim)
    
    def sequence_log_probs_from_logits(self, logits: torch.Tensor, output_ids: torch.Tensor):
        log_prob = F.log_softmax(logits, dim=-1)
        return log_prob.gather(dim=-1, index=output_ids.unsqueeze(-1)).squeeze(-1)

    def sequence_log_probs(self, sequence_ids: torch.Tensor, attention_mask: torch.Tensor):
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(mask=(attention_mask == 0), value=1)
        output = self.model.forward(
            input_ids=sequence_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        logits = output["logits"]
        log_probs = self.sequence_log_probs_from_logits(
            logits=logits[:, :-1].to(torch.float32), output_ids=sequence_ids[:, 1:]
        )
        return log_probs
    
    def compute_loss(self, log_probs: torch.Tensor, experience):
        old_log_probs = experience.action_log_probs
        log_probs_ref = experience.log_probs_ref
        action_mask = experience.action_mask
        advantages = experience.advantages

        kl = self.approx_kl_divergence(log_probs=log_probs, log_probs_ref=log_probs_ref, action_mask=action_mask)

        ratio = (log_probs - old_log_probs).exp()
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1-self.grpo_configs["clip_eps"], 1+self.grpo_configs["clip_eps"]) * advantages
        loss = - torch.min(surr1, surr2) + self.grpo_configs["kl_weight"] * kl
        loss = self.masked_mean(loss, action_mask, dim=-1).mean()

        return loss, kl.mean()
    
    def update(self, sample_experience, n_epochs: int = 1):
        for _ in range(n_epochs):
            self.model.train()

            for experience in sample_experience:
                
                log_probs = self.sequence_log_probs(
                    sequence_ids=experience.sequences, attention_mask=experience.attention_mask)
                loss, kl = self.compute_loss(log_probs=log_probs, experience=experience)

                if not loss.isfinite():
                    print(f"Loss not finite, skipping backprop, loss = {loss}")
                    print(f"Advantages = {experience.advantages}")
                    continue
                
                self.optimzer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grpo_configs["max_grad_norm"])
                print(f"loss = {loss.item() :.4f}, kl = {kl: .4f}, grad_norm = {grad_norm: .4f}")
                self.optimzer.step()
    
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    reference_model, _ = load_model(model_name, device)
    model, tokenizer = load_model(model_name, device)

    grpo = GRPO(model, tokenizer)
    train_loader, test_loader = grpo.generate_loader()

    replay_buffer = ReplayBuffer()
    pad_token_id = tokenizer.eos_token_id

    for j, batch in enumerate(train_loader):
        rollout_returns = []
        replay_buffer.clear()

        questions, answers = batch["question"], batch["answer"]

        with torch.no_grad():
            for q, a in zip(questions, answers):
                sequence_ids, returns, action_mask, completions = grpo.policy_rollout(question=q, target_answer=a)
                rollout_returns.append(returns.cpu())

                advantages = grpo.group_advantage(returns)
                attention_mask = sequence_ids != pad_token_id

                log_probs = grpo.sequence_log_probs(
                    sequence_ids=sequence_ids,
                    attention_mask=attention_mask
                )
                log_probs_ref = grpo.sequence_log_probs(
                    sequence_ids=sequence_ids,
                    attention_mask=attention_mask
                )
                kl = grpo.approx_kl_divergence(
                    log_probs=log_probs,
                    log_probs_ref=log_probs_ref,
                    action_mask=action_mask
                )

                experience = Experience(
                    sequences=sequence_ids, action_log_probs=log_probs, log_probs_ref=log_probs_ref,
                    returns=returns, advantages=advantages, attention_mask=attention_mask,
                    action_mask=action_mask, kl=kl
                )
                replay_buffer.append(experience)

        torch.cuda.empty_cache()
        episode_return = torch.stack(rollout_returns).sum()
        print(f"returns of step {j+1}: {episode_return: .4f}")

        sample_experience = DataLoader(
            replay_buffer,
            batch_size=grpo.grpo_configs["batch_size"],
            shuffle=True,
        )




    


    