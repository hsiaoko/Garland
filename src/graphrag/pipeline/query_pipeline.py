"""查询流程：给定问题，检索上下文并生成答案。"""
from typing import Dict, List

from graphrag.generation.llm_client import LLMClient
from graphrag.generation.prompt_builder import PromptBuilder
from graphrag.retrieval.rag_retriever import RAGRetriever


def run_query_pipeline(
    query: str,
    retriever: RAGRetriever,
    prompt_builder: PromptBuilder,
    llm_client: LLMClient,
) -> Dict:
    """单个问题的端到端查询流程。

    Returns:
        {
            "query": ...,          # 问题
            "context": [...],      # 检索到的三元组
            "prompt": ...,         # 送入 LLM 的 prompt
            "answer": ...,         # LLM 回复
        }
    """
    context = retriever.retrieve(query)
    prompt = prompt_builder.build(query, context, include_metadata=True)
    answer = llm_client.chat(prompt_builder.build_messages(query, context))

    return {
        "query": query,
        "context": context,
        "prompt": prompt,
        "answer": answer,
    }


def run_batch_query_pipeline(
    queries: List[str],
    retriever: RAGRetriever,
    prompt_builder: PromptBuilder,
    llm_client: LLMClient,
) -> List[Dict]:
    """批量问题查询。"""
    results = []
    for query in queries:
        result = run_query_pipeline(query, retriever, prompt_builder, llm_client)
        results.append(result)
    return results
