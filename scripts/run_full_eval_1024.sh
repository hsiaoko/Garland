#!/bin/bash
# 1024 维索引构建完成后的全量评估流水线：
# 等待索引落盘 → 召回评估 → 全量 chunk RAG → LLM judge
set -u
cd /home/zhuxk/project/graph/GraphRAG

IDX_DIR=outputs/indexes/bge-m3-chunks-1024
export CUDA_VISIBLE_DEVICES=2
export MKL_SERVICE_FORCE_INTEL=1
export LD_LIBRARY_PATH=/home/zhuxk/anaconda3/lib/python3.13/site-packages/nvidia/cu13/lib:/home/zhuxk/anaconda3/lib/python3.13/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH
export PYTHONPATH=src

echo "[chain] waiting for index files in $IDX_DIR ..."
for i in $(seq 1 180); do
  if [ -f "$IDX_DIR/vector_index.faiss" ] && [ -f "$IDX_DIR/metadata.json" ]; then
    # 等构建进程把文件写完
    sleep 30
    echo "[chain] index ready"
    break
  fi
  sleep 60
done

if [ ! -f "$IDX_DIR/vector_index.faiss" ]; then
  echo "[chain] ERROR: index not ready after 3h, abort"
  exit 1
fi

echo "[chain] === step 1: recall eval ==="
python scripts/evaluate_recall.py --stage b \
  --index-name bge-m3-chunks-1024 --embedding-model BAAI/bge-m3 --mrl-dim 0 \
  --top-k 100 --output outputs/eval_recall_1024.json

echo "[chain] === step 2: full chunk RAG (555 questions) ==="
python scripts/evaluate_chunk_rag.py --subset all \
  --index-name bge-m3-chunks-1024 --embedding-model BAAI/bge-m3 --mrl-dim 0 \
  --top-k 10 --output outputs/eval_chunk_rag_all_1024.json

echo "[chain] === step 3: LLM judge ==="
python scripts/llm_judge.py --files outputs/eval_chunk_rag_all_1024.json \
  --output outputs/llm_judge_all_1024.json

echo "[chain] === all done ==="
