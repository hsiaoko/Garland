"""AGQ（分析型图查询）框架。

将 GraphRAG 从"检索事实 → 生成答案"升级为
"提出候选 → 分类型核查 → 反馈修正 → 答案综合"的可信分析流程：

    Ctrl_B[Int → Plan → {Ret ∪ (Ind → Ver)}* → Syn]

参考 docs/agq_architecture.md。
"""
