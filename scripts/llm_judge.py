"""用 LLM-as-judge 评估 QA 答案质量。"""
import argparse
import json
import time
from pathlib import Path

from graphrag.generation.llm_client import LLMClient
from graphrag.utils.config import load_config


JUDGE_PROMPT = """You are an impartial judge evaluating whether a predicted answer correctly answers a question, given the gold standard answer.

Question: {question}

Gold Answer: {gold_answer}

Predicted Answer: {predicted_answer}

Evaluation criteria:
1. The predicted answer is CORRECT if it contains the key facts/numbers/conclusions from the gold answer, even if phrased differently.
2. The predicted answer is INCORRECT if it says "I don't know", "no information", or misses the key facts.
3. Partial correctness counts as CORRECT only if the main point is covered.

Respond with ONLY one word: CORRECT or INCORRECT."""


def judge_answer(llm_client: LLMClient, question: str, gold: str, predicted: str) -> bool:
    """用 LLM 判断预测答案是否正确。"""
    prompt = JUDGE_PROMPT.format(
        question=question,
        gold_answer=gold,
        predicted_answer=predicted,
    )
    messages = [{"role": "user", "content": prompt}]
    response = llm_client.chat(messages).strip().upper()
    if not response:
        # 推理模型在 max_tokens 过小时可能输出空（token 全被推理消耗）
        print("  [warn] empty judge response, counting as INCORRECT")
        return False
    return "CORRECT" in response and "INCORRECT" not in response


def evaluate_file(llm_client: LLMClient, path: str) -> dict:
    """评估一个 predictions 文件。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    predictions = data["predictions"]
    results = []
    correct = 0

    for i, p in enumerate(predictions, 1):
        is_correct = judge_answer(
            llm_client,
            p["question"],
            p["gold_answer"],
            p["answer"],
        )
        if is_correct:
            correct += 1
        results.append({
            "question_id": p["question_id"],
            "question": p["question"][:80],
            "correct": is_correct,
            "answer_preview": p["answer"][:100],
        })
        print(f"  [{i}/{len(predictions)}] Q{p['question_id']}: {'CORRECT' if is_correct else 'INCORRECT'}")

    accuracy = correct / len(predictions) if predictions else 0.0
    return {
        "file": path,
        "total": len(predictions),
        "correct": correct,
        "accuracy": accuracy,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-as-judge evaluation.")
    parser.add_argument(
        "--files",
        nargs="+",
        required=True,
        help="Prediction JSON files to evaluate.",
    )
    parser.add_argument("--output", default="outputs/llm_judge_results.json", help="Output JSON path.")
    args = parser.parse_args()

    config = load_config(None)
    generation_cfg = config.get("generation", {})
    llm_client = LLMClient(
        provider=generation_cfg.get("provider", "openai"),
        model=generation_cfg.get("model", "gpt-3.5-turbo"),
        api_base=generation_cfg.get("api_base"),
        api_key=generation_cfg.get("api_key"),
        temperature=0.0,
        max_tokens=512,  # 推理模型需要 token 预算，16 会导致空回复
        disable_thinking=generation_cfg.get("disable_thinking", False),
    )

    all_results = []
    for path in args.files:
        print(f"\n=== Evaluating {path} ===")
        result = evaluate_file(llm_client, path)
        all_results.append(result)
        print(f"Accuracy: {result['correct']}/{result['total']} = {result['accuracy']:.2%}")

    # 汇总
    print("\n=== Summary ===")
    for r in all_results:
        print(f"{Path(r['file']).name}: {r['accuracy']:.2%} ({r['correct']}/{r['total']})")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
