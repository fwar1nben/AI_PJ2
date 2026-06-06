import argparse
import json
from pathlib import Path

from answer_utils import exact_match, normalize_answer
from infer import load_model, predict
from qwen_ft import DEFAULT_MODEL_ID, load_examples, split_train_eval
from retrieval_fewshot import BM25Retriever, select_few_shots


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate retrieval few-shot inference on a train split.")
    parser.add_argument("--adapter-path", default="./output/Qwen/best_adapter")
    parser.add_argument("--train-path", default="train.json")
    parser.add_argument("--output-path", default="./output/fewshot_eval.json")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--cache-dir", default="./")
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--few-shot-k", type=int, default=3)
    parser.add_argument("--few-shot-max-question-chars", type=int, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--self-consistency", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--bf16", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    examples = load_examples(args.train_path)
    retrieval_examples, eval_examples = split_train_eval(examples, args.eval_ratio, args.seed)
    if args.limit and args.limit > 0:
        eval_examples = eval_examples[: args.limit]

    retriever = BM25Retriever(retrieval_examples)
    model, tokenizer = load_model(args)

    from tqdm import tqdm

    correct = 0
    errors = []
    for row in tqdm(eval_examples, desc="few-shot validation"):
        few_shots = select_few_shots(
            row,
            retriever,
            top_k=args.few_shot_k,
            max_question_chars=args.few_shot_max_question_chars,
        )
        prediction = predict(row, model, tokenizer, args, few_shots=few_shots)
        gold = normalize_answer(row["answer"])
        matched = exact_match(prediction, gold)
        correct += int(matched)
        if not matched and len(errors) < 100:
            errors.append(
                {
                    "id": row.get("id"),
                    "question": row["question"],
                    "gold": gold,
                    "prediction": normalize_answer(prediction),
                    "few_shot_ids": [shot.get("id") for shot in few_shots],
                    "few_shot_questions": [shot["question"] for shot in few_shots],
                    "few_shot_answers": [shot["answer"] for shot in few_shots],
                }
            )

    total = len(eval_examples)
    metrics = {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "few_shot_k": args.few_shot_k,
        "eval_ratio": args.eval_ratio,
        "seed": args.seed,
        "errors": errors,
    }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
    print(f"Accuracy: {metrics['accuracy']:.4f} ({correct}/{total})")
    print(f"Wrote metrics to {output_path}")


if __name__ == "__main__":
    main()
