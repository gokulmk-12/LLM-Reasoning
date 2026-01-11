import re

def extract_ra(text: str, label: str):
    think_pattern = r"<think>(.*?)</think>"
    answer_pattern = r"<answer>(.*?)</answer>"

    reward, verbose = 0, {}

    think_match = re.search(think_pattern, text, flags=re.DOTALL)
    answer_match = re.search(answer_pattern, text, flags=re.DOTALL)

    if answer_match:
        pred_answer = answer_match.group(1).strip()
        if pred_answer == label.strip():
            reward += 2.0
            verbose["Correct Answer"] = 2.0
        else:
            verbose["Incorrect Answer"] = 0.0
    else:
        verbose["Missing Answer Tag"] = 0.0
    
    if think_match and answer_match:
        think_content = think_match.group(1).strip()
        answer_content = answer_match.group(1).strip()

        if think_content and answer_content:
            reward += 1.0
            verbose["Correct Format"] = 1.0
        else:
            verbose["Inorrect Format"] = 0.0
    else:
        verbose["Incorrect Format"] = 0.0
    
    return reward, verbose