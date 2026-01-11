import re
import pandas as pd
from model import *
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader

def extract_answer(answer: str) -> int:
    pattern = r"####\s(\d+)"
    match = re.search(pattern=pattern, string=answer)
    if match:
        result = match.group(1).strip()
        return result
    return None

ds = load_dataset("openai/gsm8k", "main")
df = ds["train"].to_pandas()
df["label"] = df["answer"].apply(extract_answer)
df = df.drop(columns=['answer'])

def collate_fn(batch, tokenizer):
    input_ids = [item["input_ids"] for item in batch]
    attention_mask = [item["attention_mask"] for item in batch]

    padded = tokenizer.pad(
        {"input_ids": input_ids, "attention_mask": attention_mask},
        padding=True,
        return_tensors="pt"
    )

    labels = [item["label"] for item in batch]
    return {
        "input_ids": padded["input_ids"],
        "attention_mask": padded["attention_mask"],
        "labels": labels
    }

class ReasoningDataset(Dataset):
    def __init__(self, data: pd.DataFrame, tokenizer):
        self.data = data
        self.tokenizer = tokenizer
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        question, label = row["question"], row["label"]

        prompt = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": f"Question: {question}"
            }
        ]

        prompt_text = self.tokenizer.apply_chat_template(
            prompt,
            add_generation_prompt=True,
            continue_final_message=False,
            tokenize=False
        )
        encoded = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=False,
            truncation=True
        )
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": label
        }

_, tokenizer = load_model()
dataset = ReasoningDataset(df, tokenizer)
loader = DataLoader(
    dataset=dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=lambda batch: collate_fn(batch, tokenizer)
)

