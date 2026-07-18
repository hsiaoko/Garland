"""构建用于 LLM 生成的 prompt。"""
from typing import Dict, List


class PromptBuilder:
    """把检索到的三元组上下文组织成 prompt。"""

    SYSTEM_PROMPT = (
        "You are a helpful financial assistant. Answer the question based only on "
        "the provided knowledge graph evidence. Be concise and cite the evidence when possible."
    )

    def build(self, query: str, triplets: List[Dict], include_metadata: bool = True) -> str:
        """根据问题和上下文三元组生成 prompt。

        Args:
            query: 用户问题。
            triplets: 检索到的三元组列表，每项包含 entity/relation/target/chunk_text 等。
            include_metadata: 是否在 prompt 中附带来源文件、页码等元数据。

        Returns:
            可直接送入 LLM 的完整 prompt 字符串。
        """
        context_lines = []
        for i, triplet in enumerate(triplets, 1):
            entity = triplet.get("entity", "")
            relation = triplet.get("relation", "")
            target = triplet.get("target", "")
            chunk_text = triplet.get("chunk_text", "")
            metadata = triplet.get("metadata", {})

            # 基础三元组文本
            line = f"[{i}] {entity} --[{relation}]--> {target}"
            if chunk_text:
                line += f"\n    Evidence: {chunk_text}"

            # 附加元数据（来源文件、年份等）
            if include_metadata:
                meta_parts = []
                triplet_source = triplet.get("source")
                source_file = metadata.get("source_file")
                page_id = metadata.get("page_id")
                year = metadata.get("year")
                ticker = metadata.get("ticker")
                if triplet_source:
                    meta_parts.append(f"src={triplet_source}")
                if source_file:
                    meta_parts.append(f"source={source_file}")
                if page_id:
                    meta_parts.append(f"page={page_id}")
                if year:
                    meta_parts.append(f"year={year}")
                if ticker:
                    meta_parts.append(f"ticker={ticker}")
                if meta_parts:
                    line += f"\n    ({', '.join(meta_parts)})"

            context_lines.append(line)

        context_text = "\n\n".join(context_lines)

        prompt = (
            f"Knowledge graph context:\n"
            f"{context_text}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )
        return prompt

    def build_messages(self, query: str, triplets: List[Dict]) -> List[Dict[str, str]]:
        """构建 OpenAI 风格的消息列表。

        Returns:
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "..."},
            ]
        """
        user_content = self.build(query, triplets, include_metadata=True)
        return [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
