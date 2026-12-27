"""Token counts quoted in the write-up, measured while writing (CPU only).

    python count_tokens.py TOKENIZER_JSON training_data/test_chat.jsonl mlx_data/valid.jsonl
"""
import json
import sys

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])


def count(text):
    return len(tok.encode(text, add_special_tokens=False).ids)


decimal = []
with open(sys.argv[2]) as f:
    for line in f:
        decimal.append(count(json.loads(line)["messages"][1]["content"]))
print(f"decimal format, test pictures: {len(decimal)}, "
      f"mean {sum(decimal) / len(decimal):.0f} tokens, "
      f"min {min(decimal)}, max {max(decimal)}")

with open(sys.argv[3]) as f:
    user, answer = json.loads(f.readline())["messages"]
chat = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
        "You are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{user['content']}<|im_end|>\n"
        f"<|im_start|>assistant\n{answer['content']}<|im_end|>\n")
print(f"chat-format tokens around one answer: {count(chat) - count(answer['content'])}")
