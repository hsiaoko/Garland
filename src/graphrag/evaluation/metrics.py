"""QA 评估指标。"""
import re
import string
from collections import Counter
from typing import Dict, List


def normalize_answer(text: str) -> str:
    """对答案做简单归一化（小写、去标点、去多余空格）。

    步骤：
        1. 转小写；
        2. 去掉标点；
        3. 去掉冠词（a, an, the）；
        4. 合并多余空格。
    """
    if not text:
        return ""

    # 转小写
    text = text.lower()

    # 去掉标点
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 去掉冠词
    text = re.sub(r"\b(a|an|the)\b", " ", text)

    # 合并多余空格
    text = " ".join(text.split())

    return text


def exact_match(pred: str, gold: str) -> bool:
    """Exact Match（归一化后完全匹配）。"""
    return normalize_answer(pred) == normalize_answer(gold)


def f1_score(pred: str, gold: str) -> float:
    """Token-level F1。

    基于 normalize_answer 后的 token 计算。
    """
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()

    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)

    return f1


def evaluate_predictions(predictions: List[Dict]) -> Dict[str, float]:
    """对预测结果列表计算整体指标。

    predictions 中每个元素应包含 'answer' 和 'gold_answer'。

    Returns:
        {
            "exact_match": float,  # EM 比例
            "f1": float,           # 平均 F1
            "num_predictions": int,
        }
    """
    if not predictions:
        return {"exact_match": 0.0, "f1": 0.0, "num_predictions": 0}

    em_count = 0
    f1_sum = 0.0

    for pred in predictions:
        answer = pred.get("answer", "")
        gold_answer = pred.get("gold_answer", "")

        if exact_match(answer, gold_answer):
            em_count += 1
        f1_sum += f1_score(answer, gold_answer)

    num = len(predictions)
    return {
        "exact_match": em_count / num,
        "f1": f1_sum / num,
        "num_predictions": num,
    }
