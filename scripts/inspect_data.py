"""查看数据样例，验证加载逻辑。"""
import argparse

from graphrag.data.kg_loader import get_relationship_stats, load_kg_sample
from graphrag.data.qa_loader import filter_by_hop, list_questions, load_qa
from graphrag.utils.config import get_path, load_config


def main():
    parser = argparse.ArgumentParser(description="Inspect KG and QA samples.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument(
        "--kg_sample", type=int, default=1000, help="KG rows per file to load."
    )
    parser.add_argument(
        "--qa_sample", type=int, default=3, help="Number of QA examples to print."
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print("Config loaded.")

    # 1. 加载并打印 KG 样例
    print("\n=== KG Sample ===")
    kg_dir = get_path(config, "data.kg_dir")
    df = load_kg_sample(
        kg_dir=str(kg_dir),
        rows_per_file=args.kg_sample,
    )
    print(f"Loaded {len(df):,} triplets")

    if len(df) > 0:
        print(f"Columns: {list(df.columns)}")
        print(f"Unique entities (head): {df['entity'].nunique():,}")
        print(f"Unique entities (tail): {df['target'].nunique():,}")
        print(f"Unique relations: {df['relationship'].nunique()}")
        print(f"Year range: {df['year'].min()} - {df['year'].max()}")
        print(f"Tickers: {df['ticker'].nunique()}")

        print("\nTop relationships:")
        stats = get_relationship_stats(df, top_k=10)
        for _, row in stats.iterrows():
            print(f"  {row['relationship']}: {row['count']}")

        print("\nSample triplet:")
        sample = df.iloc[0]
        print(f"  entity: {sample['entity']} ({sample['entity_type']})")
        print(f"  relation: {sample['relationship']}")
        print(f"  target: {sample['target']} ({sample['target_type']})")
        print(f"  year: {sample['year']}, ticker: {sample['ticker']}")
        chunk = str(sample.get('chunk_text', ''))
        print(f"  chunk_text: {chunk[:200]}{'...' if len(chunk) > 200 else ''}")

    # 2. 加载并打印 QA 样例
    print("\n=== QA Sample ===")
    qa_path = get_path(config, "data.qa_path")
    qa_data = load_qa(str(qa_path))
    metadata = qa_data.get("metadata", {})
    questions = list_questions(qa_data)
    print(f"Total questions: {metadata.get('total_questions', len(questions))}")
    print(f"2-hop: {len(filter_by_hop(questions, 2))}")
    print(f"3-hop: {len(filter_by_hop(questions, 3))}")

    print(f"\nFirst {args.qa_sample} questions:")
    for q in questions[: args.qa_sample]:
        print(f"\n[Q{q.get('question_id')}] ({q.get('hop_count')}-hop)")
        print(f"  Question: {q.get('question')}")
        print(f"  Pattern: {q.get('pattern')}")
        print(f"  Answer: {q.get('answer')[:150]}{'...' if len(q.get('answer', '')) > 150 else ''}")


if __name__ == "__main__":
    main()
