import argparse
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
import math
import io
import contextlib
from finqa_eval_functions import program_tokenization, eval_program, equal_program, str_to_num

from prompt_response_token_analyser import DATA_DIR, build_prompt

# Pick the device: NVIDIA GPU (HPC) > Apple GPU (Mac) > CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# Generate a greedy response for one prompt
# Greedy by default (do_sample=False); top-p settings are used later for DPO samples
def generate(model, tokenizer, prompt, max_new_tokens=100, do_sample=False, top_p=1.0, temperature=1.0, num_samples=1):
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)

    settings = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_return_sequences": num_samples,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        settings["top_p"] = top_p
        settings["temperature"] = temperature

    with torch.no_grad():
        output_ids = model.generate(**inputs, **settings)

    # keep only the newly generated tokens of each output (drop the prompt part)
    prompt_length = inputs["input_ids"].shape[1]
    outputs = []
    for sequence in output_ids:
        new_ids = sequence[prompt_length:]
        outputs.append(tokenizer.decode(new_ids, skip_special_tokens=True))
    return outputs







# Pull the program and the answer out of the generated text
# Returns None for a part that is missing (which will count as wrong)
def parse_output(text):
    program = None
    answer = None

    for line in text.split("\n"):
        line = line.strip()
        if program is None and line.startswith("program:"):
            program = line[len("program:"):].strip()
        elif answer is None and line.startswith("answer:"):
            answer = line[len("answer:"):].strip()

    return program, answer


# ---------- Answer scoring (same rules as data cleaning, but the sign counts) ----------

def clean_number_text(s):
    s = str(s).strip().lower()
    return s.replace("$", "").replace(",", "").replace("%", "").strip()


def to_number(s):
    s = clean_number_text(s)
    if s in ("yes", "no"):
        return s
    try:
        return float(s)
    except ValueError:
        return None


def decimals_in(s):
    s = clean_number_text(s)
    if "." in s:
        return len(s.split(".")[1])
    return 0


# p = model's number, c = gold number, d = decimals the model wrote
def close_enough(p, c, d):
    # guard: rounding a non-zero gold down to 0 should not count (e.g. model says "0", gold is 0.14)
    if c != 0 and round(c, d) == 0:
        return False

    # rule 1: round gold to the model's decimals
    if abs(round(c, d) - p) < 1e-9:
        return True

    # rule 2: chop gold to the model's decimals
    chopped = math.trunc(c * 10 ** d) / 10 ** d
    if abs(chopped - p) < 1e-9:
        return True

    # rule 3: whole-number answers, within 1%
    if d == 0 and abs(p - c) <= 0.01 * abs(c):
        return True

    return False


def answer_correct(pred, gold):
    if pred is None:
        return False

    p = to_number(pred)
    g = to_number(gold)
    if p is None or g is None:
        return False

    # yes/no questions
    if isinstance(p, str) or isinstance(g, str):
        return p == g

    # if the model wrote %, gold may be a decimal (0.141) or already a percent (14.1)
    if "%" in pred:
        candidates = [g, g * 100]
    else:
        candidates = [g]

    d = decimals_in(pred)
    for c in candidates:
        if close_enough(p, c, d):
            return True
    return False




# ---------- Program and execution scoring (official FinQA functions + our tidy step) ----------

# Write every number in one standard spelling: const_5, 5.0, 5 -> "5"; 23.6% -> "0.236"
# Operations, brackets, step references (#0) and table row names are left as they are
def tidy_tokens(tokens):
    tidy = []
    for token in tokens:
        if token.endswith("(") or token == ")" or token == "EOF" or token.startswith("#"):
            tidy.append(token)
            continue
        try:
            value = str_to_num(token)
        except ValueError:          # e.g. a row name containing "const"
            value = "n/a"
        if value == "n/a":
            tidy.append(token)      # a table row name or "none"
        else:
            tidy.append(format(value, ".10g"))
    return tidy


# Program accuracy: tidy both programs, then FinQA's symbolic equivalence check
def program_correct(pred, gold):
    if pred is None:
        return False
    try:
        gold_tokens = tidy_tokens(program_tokenization(gold))
        pred_tokens = tidy_tokens(program_tokenization(pred))
        # equal_program prints "structure error" for broken programs; hide that output
        with contextlib.redirect_stdout(io.StringIO()):
            return equal_program(gold_tokens, pred_tokens)
    except Exception:
        return False


# Execution accuracy: run the model's program with FinQA's executor, compare with gold exe_ans
def execution_correct(pred_program, example):
    if pred_program is None:
        return False

    tokens = program_tokenization(pred_program)
    invalid, result = eval_program(tokens, example["table"])
    if invalid:
        return False

    gold = example["exe_ans"]
    if gold in ("yes", "no"):
        return result == gold
    try:
        gold = round(float(gold), 5)
    except ValueError:
        return False
    return result == gold









# Handmade pairs to check scoring without a model
def test_scoring():
    print("\n---------- programs (pred, gold) ----------")
    program_tests = [
        ("divide(637, 5.0)", "divide(637, const_5)"),                                    # constant -> True
        ("divide(56, 8.1)", "divide(56.0, 8.1)"),                                       # 56 = 56.0 -> True
        ("divide(9896, 23.6%)", "divide(9896, 0.236)"),                                 # percent -> True
        ("add(5, 3)", "add(3, 5)"),                                                     # order (add) -> True now
        ("divide(56.0, 8.1)", "divide(8.1, 56.0)"),                                     # swapped divide -> False
        ("divide(2.5, 1.6)", "subtract(2.5, 1.6), divide(#0, 1.6)"),                    # different calculation -> False
        ("divide(637, 5", "divide(637, const_5)"),                                      # broken program -> False
        (None, "divide(8.1, 56.0)"),                                                    # missing -> False
    ]
    for pred, gold in program_tests:
        print(f"{repr(pred):40} vs {gold:38} -> {program_correct(pred, gold)}")

    print("\n---------- execution (pred program, gold exe_ans) ----------")
    table = [["", "2019", "2018"], ["revenue", "$ 100", "$ 80"]]
    execution_tests = [
        ("divide(59.1, 98.0)", "0.60306"),           # right program -> True
        ("divide(98.0, 59.1)", "0.60306"),           # swapped -> False
        ("add(3, 5)", "8.0"),                        # -> True
        ("table_sum(revenue, none)", "180.0"),       # table operation -> True
        ("greater(5, 3)", "yes"),                    # yes/no -> True
        ("divide(1, 0)", "1.0"),                     # division by zero = invalid -> False
        (None, "8.0"),                               # missing -> False
    ]
    for pred, gold in execution_tests:
        example = {"table": table, "exe_ans": gold}
        print(f"{repr(pred):30} vs {gold:10} -> {execution_correct(pred, example)}")


# Handmade examples to check parse_output without a model
def test_parsing():
    tests = [
        "program: divide(637, 5.0)\nanswer: 127.4",                         # normal
        "Answer:\nA\nB\nThe answer is \\boxed{C}",                          # base-model style, no format
        "program: subtract(5, 3)\n",                                        # answer missing
        "program: add(1, 2)\nanswer: 3\nprogram: add(9, 9)\nanswer: 18",    # repeats: keep the first
        "program: divide(1, 4)\nanswer: ",                                  # empty answer
    ]
    for text in tests:
        program, answer = parse_output(text)
        print(f"{repr(text)}\n   -> program: {program} | answer: {repr(answer)}\n")




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="../saved_models/sft")
    parser.add_argument("--split", type=str, default="val-clean")
    parser.add_argument("--test_parsing", action="store_true")
    parser.add_argument("--test_scoring", action="store_true")
    args = parser.parse_args()

    if args.test_parsing:
        test_parsing()
        exit()

    if args.test_scoring:
        test_scoring()
        exit()

    print(f"Device: {device}")
    print(f"Loading model from: {args.model_dir}")

    # 1. Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=model_dtype)
    model.to(device)
    model.eval()

    # 2. Take one example
    data = load_from_disk(f"{DATA_DIR}/{args.split}")
    example = data[0]

    # 3. Generate
    prompt = build_prompt(example)
    output = generate(model, tokenizer, prompt)[0]

    # 4. Show gold vs generated
    print("\n========== QUESTION ==========")
    print(example["question"])
    print("\n========== GOLD ==========")
    print(f"program: {example['program']}")
    print(f"answer: {example['exe_ans']}")
    print("\n========== GENERATED (raw) ==========")
    print(output)