import argparse
import inspect
import json
import random
from pathlib import Path


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for the math solver task.")
    parser.add_argument("--train-path", default="train.json")
    parser.add_argument("--output-dir", default="./output/Qwen")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--cache-dir", default="./")
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--no-swanlab", action="store_true")
    parser.add_argument("--swanlab-project", default="Qwen2.5-0.5B-math-lora")
    parser.add_argument("--swanlab-experiment", default="qwen25-05b-lora-math")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 instead of bf16.")
    return parser.parse_args()


def load_examples(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    for idx, row in enumerate(data):
        missing = {"question", "instruction", "answer"} - set(row)
        if missing:
            raise ValueError(f"Row {idx} is missing fields: {sorted(missing)}")
    return data


def split_train_eval(examples, eval_ratio, seed):
    if not 0 <= eval_ratio < 1:
        raise ValueError("--eval-ratio must be in [0, 1).")
    indices = list(range(len(examples)))
    random.Random(seed).shuffle(indices)
    eval_size = int(len(indices) * eval_ratio)
    eval_indices = set(indices[:eval_size])
    train_data = [row for idx, row in enumerate(examples) if idx not in eval_indices]
    eval_data = [row for idx, row in enumerate(examples) if idx in eval_indices]
    return train_data, eval_data


def build_prompt(example):
    return (
        f"<|im_start|>system\n{example['instruction']}<|im_end|>\n"
        f"<|im_start|>user\n{example['question']}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def tokenize_example(example, tokenizer, max_length):
    prompt = tokenizer(build_prompt(example), add_special_tokens=False)
    response = tokenizer(str(example["answer"]), add_special_tokens=False)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id

    input_ids = prompt["input_ids"] + response["input_ids"] + [eos_id]
    attention_mask = prompt["attention_mask"] + response["attention_mask"] + [1]
    labels = [-100] * len(prompt["input_ids"]) + response["input_ids"] + [eos_id]

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        labels = labels[:max_length]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def tokenize_dataset(examples, tokenizer, max_length):
    return [tokenize_example(row, tokenizer, max_length) for row in examples]


def training_arguments(args):
    from transformers import TrainingArguments

    kwargs = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "logging_steps": args.logging_steps,
        "num_train_epochs": args.epochs,
        "save_steps": args.save_steps,
        "learning_rate": args.learning_rate,
        "save_on_each_node": True,
        "gradient_checkpointing": True,
        "report_to": "none" if args.no_swanlab else ["swanlab"],
        "seed": args.seed,
        "data_seed": args.seed,
    }

    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "epoch" if args.eval_ratio > 0 else "no"
    else:
        kwargs["evaluation_strategy"] = "epoch" if args.eval_ratio > 0 else "no"

    if "save_strategy" in signature.parameters:
        kwargs["save_strategy"] = "steps"

    if args.fp16:
        kwargs["fp16"] = True
    else:
        kwargs["bf16"] = True

    return TrainingArguments(**kwargs)


def maybe_swanlab_callback(args):
    if args.no_swanlab:
        return []
    from swanlab.integration.huggingface import SwanLabCallback

    return [
        SwanLabCallback(
            project=args.swanlab_project,
            experiment_name=args.swanlab_experiment,
            config={
                "model": args.model_id,
                "dataset": args.train_path,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
            },
        )
    ]


def main():
    import torch
    from modelscope import AutoTokenizer, snapshot_download
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq, Trainer

    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    examples = load_examples(args.train_path)
    train_examples, eval_examples = split_train_eval(examples, args.eval_ratio, args.seed)
    print(f"Loaded {len(examples)} rows from {args.train_path}")
    print(f"Training rows: {len(train_examples)}; validation rows: {len(eval_examples)}")

    model_dir = snapshot_download(args.model_id, cache_dir=args.cache_dir, revision="master")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if args.fp16 else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", torch_dtype=dtype)
    model.enable_input_require_grads()

    train_dataset = tokenize_dataset(train_examples, tokenizer, args.max_length)
    eval_dataset = tokenize_dataset(eval_examples, tokenizer, args.max_length) if eval_examples else None

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=TARGET_MODULES,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=training_arguments(args),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        callbacks=maybe_swanlab_callback(args),
    )

    trainer.train()
    trainer.save_model(Path(args.output_dir) / "final_adapter")

    if not args.no_swanlab:
        import swanlab

        swanlab.finish()


if __name__ == "__main__":
    main()
