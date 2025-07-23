class Experience:
    def __init__(self, sequences=None, action_log_probs=None, log_probs_ref=None,
        returns=None, advantages=None, attention_mask=None, action_mask=None, kl=None):
        self.sequences = sequences if sequences is not None else []
        self.action_log_probs = action_log_probs if action_log_probs is not None else []
        self.log_probs_ref = log_probs_ref if log_probs_ref is not None else []
        self.returns = returns if returns is not None else []
        self.advantages = advantages if advantages is not None else []
        self.attention_mask = attention_mask if attention_mask is not None else []
        self.action_mask = action_mask if action_mask is not None else []
        self.kl = kl if kl is not None else []

        self._keys = [
            "sequences", "action_log_probs", "log_probs_ref", "returns",
            "advantages", "attention_mask", "action_mask", "kl"
        ]

    def __repr__(self):
        return f"Experience({{{', '.join(f'{k}={getattr(self, k)}' for k in self._keys)}}})"
    
    def __getitem__(self, key):
        if key in self._keys:
            return getattr(self, key)
        raise KeyError(f"{key} not found in Experience.")

    def __setitem__(self, key, value):
        if key in self._keys:
            setattr(self, key, value)
        else:
            raise KeyError(f"{key} not found in Experience.")
    
    def to_dict(self):
        return {k: getattr(self, k) for k in self._keys}
    
def split_experience_batch(experience: Experience) -> list[Experience]:
    num_samples = len(experience.sequences)
    result = []
    for i in range(num_samples):
        exp = Experience()
        for key in experience._keys:
            getattr(exp, key).append(getattr(experience, key)[i])
        result.append(exp)
    return result

class ReplayBuffer:
    def __init__(self, limit: int = 0):
        self.limit = limit
        self.items: list[Experience] = []
    
    def append(self, experience: Experience):
        items = split_experience_batch(experience)
        self.items.extend(items)
        if self.limit > 0:
            samples_to_remove = len(self.items) - self.limit
            if samples_to_remove > 0:
                self.items = self.items[samples_to_remove:]
    
    def clear(self):
        self.items.clear()
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx: int):
        return self.items[idx]