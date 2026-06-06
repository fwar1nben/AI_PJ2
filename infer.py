import argparse
import csv
import json
from pathlib import Path

from answer_utils import majority_vote, normalize_answer
from retrieval_fewshot import BM25Retriever, select_few_shots


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def parse_args():
    parser = argparse.ArgumentParser(description="Generate DataFountain submission CSV.")
    parser.add_argument("--adapter-path", default="./output/Qwen/best_adapter")
    parser.add_argument("--input-path", default="test.json")
    parser.add_argument("--output-path", default="submit.csv")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--cache-dir", default="./")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--self-consistency", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=0, help="Limit rows for smoke tests; 0 means all rows.")
    parser.add_argument("--few-shot-k", type=int, default=0)
    parser.add_argument("--few-shot-train-path", default="train.json")
    parser.add_argument("--few-shot-max-question-chars", type=int, default=120)
    parser.add_argument("--bf16", action="store_true", help="Use bf16 instead of the ROCm-friendly fp16 default.")
    return parser.parse_args()


def load_rows(path, limit=0):
    with open(path, "r", encoding="utf-8") as file:
        rows = json.load(file)
    if limit and limit > 0:
        rows = rows[:limit]
    return rows


def load_few_shot_retriever(args):
    if args.few_shot_k <= 0:
        return None
    train_rows = load_rows(args.few_shot_train_path)
    train_rows = [row for row in train_rows if "question" in row and "answer" in row]
    print(f"Loaded {len(train_rows)} retrieval examples from {args.few_shot_train_path}")
    return BM25Retriever(train_rows)


def build_prompt(row, few_shots=None):
    parts = [f"<|im_start|>system\n{row['instruction']}<|im_end|>\n"]
    for shot in few_shots or []:
        parts.append(f"<|im_start|>user\n{shot['question']}<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{normalize_answer(shot['answer'])}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{row['question']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def generate_once(model, tokenizer, row, few_shots, max_new_tokens, do_sample, temperature, top_p):
    import torch

    device = next(model.parameters()).device
    encoded = tokenizer(build_prompt(row, few_shots=few_shots), return_tensors="pt", add_special_tokens=False).to(device)
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    with torch.no_grad():
        generated = model.generate(**encoded, **generation_kwargs)
    new_tokens = generated[0][encoded["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def predict(row, model, tokenizer, args, few_shots=None):
    do_sample = args.self_consistency > 1
    raw_predictions = [
        generate_once(
            model,
            tokenizer,
            row,
            few_shots=few_shots,
            max_new_tokens=args.max_new_tokens,
            do_sample=do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        for _ in range(max(1, args.self_consistency))
    ]
    if len(raw_predictions) == 1:
        return normalize_answer(raw_predictions[0])
    return majority_vote(raw_predictions)


def load_model(args):
    import torch
    from modelscope import AutoTokenizer, snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    adapter_path = Path(args.adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter path does not exist: {adapter_path}")

    model_dir = snapshot_download(args.model_id, cache_dir=args.cache_dir, revision="master")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", torch_dtype=dtype)
    model = PeftModel.from_pretrained(model, model_id=str(adapter_path))
    model.eval()
    return model, tokenizer


def write_submission(rows, predictions, output_path):
    with open(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "ret"])
        for row, prediction in zip(rows, predictions):
            writer.writerow([row["id"], prediction])


def main():
    args = parse_args()
    rows = load_rows(args.input_path, limit=args.limit)
    retriever = load_few_shot_retriever(args)
    model, tokenizer = load_model(args)

    from tqdm import tqdm

    predictions = []
    for row in tqdm(rows, desc="infer"):
        few_shots = select_few_shots(
            row,
            retriever,
            top_k=args.few_shot_k,
            max_question_chars=args.few_shot_max_question_chars,
        )
        predictions.append(predict(row, model, tokenizer, args, few_shots=few_shots))
    write_submission(rows, predictions, args.output_path)
    print(f"Wrote {len(predictions)} predictions to {args.output_path}")


if __name__ == "__main__":
    main()
