"""评估预测答案。"""
import argparse
import json

from graphrag.evaluation.metrics import evaluate_predictions
from graphrag.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate QA predictions.")
    parser.add_argument("predictions", help="Path to predictions JSON.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument("--output", default=None, help="Path to write evaluation JSON.")
    args = parser.parse_args()

    config = load_config(args.config)

    with open(args.predictions, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    # TODO: 计算并输出评估指标
    metrics = evaluate_predictions(predictions)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    output_path = args.output or config["output"]["eval_path"]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Evaluation written to {output_path}")


if __name__ == "__main__":
    main()
