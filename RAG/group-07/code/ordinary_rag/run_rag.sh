#!/bin/bash

# ==========================================================
# 串行执行脚本（总计 10,000 条）：
# 1. 测试/评测集 (test_eval): 3,000 条 (已完成，直接跳过)
# 2. 训练集 (train):          6,500 条 (已跑 ~1,600 条，续跑至 6,500 条)
# 3. 验证集 (val):              500 条 (接着跑完最后 500 条)
# ==========================================================

export SILICONFLOW_API_KEY="${SILICONFLOW_API_KEY:-sk-请替换为您的密钥}"
MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
MAX_TPM=45000

PROCESSED_DIR="./processed_data"
LOG_DIR="./logs"

EVAL_DATA="${PROCESSED_DIR}/test_eval_api.jsonl"
TRAIN_DATA="${PROCESSED_DIR}/train_api.jsonl"
VAL_DATA="${PROCESSED_DIR}/val_api.jsonl"

# 保持原有日志文件名不变，确保无缝读取已完成的 3000 条和 1600 条断点记录
EVAL_LOG="${LOG_DIR}/qwen_initial_test_eval_3000.jsonl"
TRAIN_LOG="${LOG_DIR}/qwen_initial_train_6500.jsonl"
VAL_LOG="${LOG_DIR}/qwen_initial_val_500.jsonl"
PROGRESS_LOG="${LOG_DIR}/progress.log"

# 三大划分目标配额：3000 + 6500 + 500 = 10000 条
EVAL_TARGET=3000
TRAIN_TARGET=6500
VAL_TARGET=500
TOTAL_TARGET=$((EVAL_TARGET + TRAIN_TARGET + VAL_TARGET))

mkdir -p "$PROCESSED_DIR" "$LOG_DIR"

if [[ "$SILICONFLOW_API_KEY" == "sk-请替换为您的密钥" || -z "$SILICONFLOW_API_KEY" ]]; then
    echo "[Error] 请先设置环境变量: export SILICONFLOW_API_KEY='sk-xxx'"
    exit 1
fi

count_lines() {
    if [[ -f "$1" ]]; then
        wc -l < "$1" | tr -d ' '
    else
        echo 0
    fi
}

log_progress() {
    local stage="$1"
    local eval_done=$(count_lines "$EVAL_LOG")
    local train_done=$(count_lines "$TRAIN_LOG")
    local val_done=$(count_lines "$VAL_LOG")
    local total_done=$((eval_done + train_done + val_done))
    local pct=$(awk "BEGIN {printf \"%.2f\", ($total_done / $TOTAL_TARGET) * 100}")
    local ts=$(date "+%Y-%m-%d %H:%M:%S")
    echo "[$ts] [$stage] 测试集: ${eval_done}/${EVAL_TARGET} | 训练集: ${train_done}/${TRAIN_TARGET} | 验证集: ${val_done}/${VAL_TARGET} | 总进度: ${total_done}/${TOTAL_TARGET} (${pct}%)" >> "$PROGRESS_LOG"
}

start_monitor() {
    local stage_name="$1"
    (
        while true; do
            log_progress "$stage_name"
            sleep 30
        done
    ) &
    MONITOR_PID=$!
}

stop_monitor() {
    if [[ -n "$MONITOR_PID" ]]; then
        kill "$MONITOR_PID" 2>/dev/null
        wait "$MONITOR_PID" 2>/dev/null
        MONITOR_PID=""
    fi
}

trap 'stop_monitor; log_progress "PAUSED (Ctrl+C)"; echo -e "\n[Paused] 任务已安全暂停，进度已保存在 ${LOG_DIR}，下次运行 ./run_rag.sh 将自动续跑！"; exit 130' INT TERM

echo "=========================================================="
echo " 启动串行任务 (3000测试 + 6500训练 + 500验证 = 10,000条)"
echo " 实时进度日志: tail -f ${PROGRESS_LOG}"
echo "=========================================================="
log_progress "START_10K"

# ----------------------------------------------------------
# Step 1: 检查划分数据文件 (已存在则 0 秒跳过)
# ----------------------------------------------------------
EVAL_DATA_LINES=$(count_lines "$EVAL_DATA")
TRAIN_DATA_LINES=$(count_lines "$TRAIN_DATA")
VAL_DATA_LINES=$(count_lines "$VAL_DATA")

if [[ "$EVAL_DATA_LINES" -lt "$EVAL_TARGET" || "$TRAIN_DATA_LINES" -lt "$TRAIN_TARGET" || "$VAL_DATA_LINES" -lt "$VAL_TARGET" ]]; then
    echo "[Step 1/4] 正在运行 data_processor_api.py 生成固定划分数据集..."
    python3 -u data_processor_api.py 2>&1 | tee -a "$PROGRESS_LOG"
else
    echo "[Step 1/4] 数据集文件已就绪 (测试集:${EVAL_DATA_LINES} 训练集:${TRAIN_DATA_LINES} 验证集:${VAL_DATA_LINES})，直接跳过切分。"
fi

# ----------------------------------------------------------
# Step 2: 串行任务 1 —— 测试/评测集 3,000 条
# ----------------------------------------------------------
EVAL_DONE=$(count_lines "$EVAL_LOG")
if [[ "$EVAL_DONE" -lt "$EVAL_TARGET" ]]; then
    echo ""
    echo "[Step 2/4] 执行测试集推理 (当前进度: ${EVAL_DONE} / ${EVAL_TARGET})..."
    start_monitor "Task1-TestEval"

    caffeinate -i python3 -u siliconflow_initial_rag.py \
        --data_jsonl "$EVAL_DATA" \
        --output_log "$EVAL_LOG" \
        --model "$MODEL_NAME" \
        --max_samples "$EVAL_TARGET" \
        --max_tpm "$MAX_TPM"

    stop_monitor
    log_progress "Task1-Check"
else
    echo "[Step 2/4] 测试集 3,000 条已全部完成 (${EVAL_DONE}/${EVAL_TARGET})，直接跳过！"
fi

EVAL_DONE=$(count_lines "$EVAL_LOG")
if [[ "$EVAL_DONE" -lt "$EVAL_TARGET" ]]; then
    echo "[Paused] 测试集当前完成 ${EVAL_DONE}/${EVAL_TARGET} 条，脚本已停止。"
    exit 0
fi

# ----------------------------------------------------------
# Step 3: 串行任务 2 —— 训练集 6,500 条 (从 ~1,600 条续跑)
# ----------------------------------------------------------
TRAIN_DONE=$(count_lines "$TRAIN_LOG")
if [[ "$TRAIN_DONE" -lt "$TRAIN_TARGET" ]]; then
    echo ""
    echo "[Step 3/4] 执行训练集推理 (当前进度: ${TRAIN_DONE} / ${TRAIN_TARGET}，剩余 $((TRAIN_TARGET - TRAIN_DONE)) 条)..."
    start_monitor "Task2-Train"

    caffeinate -i python3 -u siliconflow_initial_rag.py \
        --data_jsonl "$TRAIN_DATA" \
        --output_log "$TRAIN_LOG" \
        --model "$MODEL_NAME" \
        --max_samples "$TRAIN_TARGET" \
        --max_tpm "$MAX_TPM"

    stop_monitor
    log_progress "Task2-Check"
else
    echo "[Step 3/4] 训练集 6,500 条已全部完成 (${TRAIN_DONE}/${TRAIN_TARGET})，直接跳过！"
fi

TRAIN_DONE=$(count_lines "$TRAIN_LOG")
if [[ "$TRAIN_DONE" -lt "$TRAIN_TARGET" ]]; then
    echo "[Paused] 训练集当前完成 ${TRAIN_DONE}/${TRAIN_TARGET} 条，脚本已停止。下次运行 ./run_rag.sh 继续。"
    exit 0
fi

# ----------------------------------------------------------
# Step 4: 串行任务 3 —— 验证集 500 条 (val_api.jsonl)
# ----------------------------------------------------------
VAL_DONE=$(count_lines "$VAL_LOG")
if [[ "$VAL_DONE" -lt "$VAL_TARGET" ]]; then
    echo ""
    echo "[Step 4/4] 执行验证集推理 (当前进度: ${VAL_DONE} / ${VAL_TARGET}，剩余 $((VAL_TARGET - VAL_DONE)) 条)..."
    start_monitor "Task3-Val"

    caffeinate -i python3 -u siliconflow_initial_rag.py \
        --data_jsonl "$VAL_DATA" \
        --output_log "$VAL_LOG" \
        --model "$MODEL_NAME" \
        --max_samples "$VAL_TARGET" \
        --max_tpm "$MAX_TPM"

    stop_monitor
    log_progress "Task3-Check"
else
    echo "[Step 4/4] 验证集 500 条已全部完成 (${VAL_DONE}/${VAL_TARGET})，直接跳过！"
fi

VAL_DONE=$(count_lines "$VAL_LOG")
if [[ "$VAL_DONE" -lt "$VAL_TARGET" ]]; then
    echo "[Paused] 验证集当前完成 ${VAL_DONE}/${VAL_TARGET} 条，脚本已停止。下次运行 ./run_rag.sh 继续。"
    exit 0
fi

log_progress "ALL_10000_FINISHED"
echo ""
echo "=========================================================="
echo " 10,000 条串行任务全部完成！"
echo " 1. 测试集结果 (${EVAL_DONE}条): ${EVAL_LOG}"
echo " 2. 训练集结果 (${TRAIN_DONE}条): ${TRAIN_LOG}"
echo " 3. 验证集结果 (${VAL_DONE}条):   ${VAL_LOG}"
echo " 4. 进度日志: ${PROGRESS_LOG}"
echo "=========================================================="