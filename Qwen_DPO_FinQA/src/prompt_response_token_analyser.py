'''
promp_response_token_analyser.py
tokenizes the prompt (question + text + table) and response (math program scrippt + final numerical answer).
analyses how many tokens/ token length each prompt and response token has
goal: use the token length analysis to decide how I want to build the tensors for each example - QWEN has options for 
1,024 ,2,048 ,3,072 , 4,096. (note to self - related this to positional embeddings and paddings we learnt in BERT's 512 tokenization in A4) 

'''


import random
from datasets import load_from_disk
from transformers import AutoTokenizer
from pathlib import Path
random.seed(0)


MODEL_NAME = "Qwen/Qwen3-0.6B"
DATA_DIR = Path(__file__).resolve().parent.parent / "cleaned-data"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# Turn the table (list of rows) into text: one row per line, cells separated by " | "
def table_to_text(table):
    lines = []
    for row in table:
        lines.append(" | ".join(row))
    return "\n".join(lines)


# Prompt = question first, then the document, then the question again
def build_prompt(example):
    question = example["question"]
    pre_text = " ".join(example["pre_text"])
    post_text = " ".join(example["post_text"])
    table = table_to_text(example["table"])

    prompt = (
        f"Question: {question}\n\n"
        f"Text:\n{pre_text}\n\n"
        f"Table:\n{table}\n\n"
        f"Text:\n{post_text}\n\n"
        f"Question: {question}\n"
    )
    return prompt


#prompt builder for base Qwen , not pre-tuned

INSTRUCTION = (
    "You are given a financial report and a question. Answer by writing a program "
    "that computes the answer, using only these operations: add, subtract, multiply, "
    "divide, exp, greater, table_sum, table_average, table_max, table_min. "
    "Each operation takes two arguments. Use numbers from the report, constants such "
    "as const_100, or #0, #1 to refer to the result of an earlier step. Table "
    "operations take a row name and none, e.g. table_sum(revenue, none). "
    "Separate steps with \", \".\n"
    "Reply in exactly two lines, and nothing else:\n"
    "program: <your program>\n"
    "answer: <the final numeric result only, with no working or units>\n\n"
)


# Zero-shot prompt for the untuned model: instruction + the usual prompt,
# wrapped in Qwen's chat template (thinking switched off)
def build_instruct_prompt(example, tokenizer):
    content = INSTRUCTION + build_prompt(example)
    messages = [{"role": "user", "content": content}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )







# Response = program + answer, ending with the end-of-sequence token so the model learns to stop
def build_response(example):
    response = (
        f"program: {example['program']}\n"
        f"answer: {example['exe_ans']}"
        f"{tokenizer.eos_token}"
    )
    return response


# Tokenize and count prompt and response tokens for every example in a split 
def measure_lengths(data):
    prompt_lengths = []
    response_lengths = []
    total_lengths = []

    for example in data:
        prompt_ids = tokenizer(build_prompt(example))["input_ids"]
        response_ids = tokenizer(build_response(example))["input_ids"]

        prompt_lengths.append(len(prompt_ids))
        response_lengths.append(len(response_ids))
        total_lengths.append(len(prompt_ids) + len(response_ids))

    return prompt_lengths, response_lengths, total_lengths


def summarize(name, lengths):
    lengths = sorted(lengths)
    n = len(lengths)
    avg = sum(lengths) / n
    p95 = lengths[int(0.95 * n)]
    p99 = lengths[int(0.99 * n)]
    print(f"{name}: avg {avg:.0f} | 95% {p95} | 99% {p99} | max {lengths[-1]}")


if __name__ == "__main__":

    # 1. Quick check on one training example
    train_data = load_from_disk(f"{DATA_DIR}/train-clean")
    example = train_data[0]

    print("========== PROMPT ==========")
    print(build_prompt(example))
    print("========== RESPONSE ==========")
    print(build_response(example))

    # 2. Token lengths over the training set
    prompt_lengths, response_lengths, total_lengths = measure_lengths(train_data)

    print("\n========== TOKEN LENGTHS (train) ==========")
    summarize("prompt  ", prompt_lengths)
    summarize("response", response_lengths)
    summarize("total   ", total_lengths)

    # 3. How many examples would be cut at different max lengths
    for max_len in [1024, 2048, 3072, 4096]:
        too_long = sum(1 for t in total_lengths if t > max_len)
        print(f"longer than {max_len}: {too_long} examples")