#!/bin/bash

# ================================================================================
# PLS-ZO Tasks Sweep Script
# 
# ================================================================================


GPUS=(4 5 6)
# TASKS=(
#     "SST2"
#     "RTE"
#     "CB"
#     "BoolQ"
#     "WSC"
#     "WIC"
#     "MultiRC"
#     "Copa"
#     "ReCoRD"
#     "SQuAD"
#     "DROP"
# )
TASKS=(
    "CB"
    "BoolQ"
    "MultiRC"
    "ReCoRD"
    "SQuAD"
    "DROP"
)

MODEL=${MODEL:-facebook/opt-1.3b}
MODEL_PATH=${MODEL_PATH:-/home/xxx/workspace/model/opt-1.3b}
MODE=${MODE:-lora}
TRAINER=${TRAINER:-plszo_sgd}

BS=${BS:-16}
EPS=${EPS:-1e-3}
STEPS=${STEPS:-20000}
LR=${LR:-1e-5}
SEED=${SEED:-0}

PLS_BETA=${PLS_BETA:-0.9}
PLS_GAMMA=${PLS_GAMMA:-0.99}
PLS_LAMBDA=${PLS_LAMBDA:-0}
PLS_RESET_S=${PLS_RESET_S:-False}

declare -A GPU_PIDS
declare -A GPU_TASKS

# 初始化
for gpu in "${GPUS[@]}"; do
    GPU_PIDS[$gpu]=""
    GPU_TASKS[$gpu]=""
done


find_free_gpu() {
    while true; do
        for gpu in "${GPUS[@]}"; do
            local pid="${GPU_PIDS[$gpu]}"
            if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
                echo "$gpu"
                return 0
            fi
        done
        sleep 10
    done
}

run_task() {
    local task=$1
    local gpu=$2
    
    echo "========================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting task: $task on GPU $gpu"
    echo "========================================"
    
    local TRAIN=1000
    local DEV=500
    local EVAL=1000
    local EXTRA_ARGS=""
    local TASK_ARGS=""
    
    if [ "$MODE" == "prefix" ]; then
        EXTRA_ARGS="--prefix_tuning --num_prefix 5 --no_reparam --prefix_init_by_real_act"
    elif [ "$MODE" == "lora" ]; then
        EXTRA_ARGS="--lora --lora_r 8 --lora_alpha 16"
    elif [ "$MODE" == "prompt" ]; then
        EXTRA_ARGS="--prompt_tuning --num_virtual_tokens 10 --prompt_init_by_real_tokens"
    fi
    
    case $task in
        CB)
            DEV=100
            ;;
        Copa)
            DEV=100
            TASK_ARGS="--train_as_classification False"
            ;;
        ReCoRD)
            TASK_ARGS="--train_as_classification False"
            ;;
        DROP)
            TASK_ARGS="--train_as_classification False"
            ;;
        SQuAD)
            TASK_ARGS="--train_as_classification False"
            ;;
    esac
    
    local PLS_ARGS=""
    if [ "$TRAINER" == "plszo_sgd" ]; then
        PLS_ARGS="--pls_beta $PLS_BETA --pls_gamma $PLS_GAMMA --pls_lambda $PLS_LAMBDA --pls_reset_S $PLS_RESET_S"
    fi
    
    MODEL_NAME=(${MODEL//\// })
    MODEL_NAME="${MODEL_NAME[-1]}"
    
    local TAG="${TRAINER}-${task}-0-${MODEL_NAME}-OPTIM_${MODE}-STEP${STEPS}-adamw-LR${LR}-ZOEPS${EPS}-T${TRAIN}-gauss_rank24-Q1-bs${BS}-PLSbeta${PLS_BETA}-gamma${PLS_GAMMA}-lambda${PLS_LAMBDA}-resetS${PLS_RESET_S}"
    local OUTPUT_DIR="result/glue/$task/$MODEL_NAME/$MODE/$TRAINER/v1/$TAG"
    local RESULT_FILE="${OUTPUT_DIR}/results.json"
    local LOG_FILE="${OUTPUT_DIR}/training.log"
    
    mkdir -p "$OUTPUT_DIR"
    
    CUDA_VISIBLE_DEVICES=$gpu \
    HF_ENDPOINT=https://hf-mirror.com \
    WANDB_DISABLED=true \
    python run.py \
        --task_name=$task \
        --model_name=$MODEL \
        --model_path $MODEL_PATH \
        --train_set_seed $SEED --num_train $TRAIN --num_dev $DEV --num_eval $EVAL --logging_steps 10 \
        --max_steps $STEPS \
        --trainer $TRAINER \
        --output_dir $OUTPUT_DIR --result_file $RESULT_FILE \
        --learning_rate $LR --zo_eps $EPS --per_device_train_batch_size $BS --lr_scheduler_type "constant" \
        --load_best_model_at_end --evaluation_strategy steps --save_strategy steps --save_total_limit 1 \
        --eval_steps 500 --save_steps 500 \
        --train_as_classification \
        --num_train_epochs=5 \
        --perturbation_mode=two_side \
        --weight_decay=0 --gauss_rank=24 --update_interval=1000 \
        --report_to tensorboard \
        $EXTRA_ARGS \
        $PLS_ARGS \
        $TASK_ARGS \
        2>&1 | tee >(grep -v "s/it\|%|" > "$LOG_FILE") &
    
    local pid=$!
    GPU_PIDS[$gpu]=$pid
    GPU_TASKS[$gpu]=$task
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Task $task started on GPU $gpu (PID: $pid)"
}


echo "========================================"
echo "PLS-ZO Tasks Sweep"
echo "========================================"
echo "GPUs: ${GPUS[@]}"
echo "Tasks: ${TASKS[@]}"
echo "Trainer: $TRAINER"
echo "Model: $MODEL"
echo "========================================"
echo ""

for task in "${TASKS[@]}"; do
    gpu=$(find_free_gpu)

    if [[ -n "${GPU_TASKS[$gpu]}" ]]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU $gpu finished task: ${GPU_TASKS[$gpu]}"
    fi
    run_task "$task" "$gpu"
    sleep 2
done


echo ""
echo "========================================"
echo "All tasks submitted. Waiting for completion..."
echo "========================================"

for gpu in "${GPUS[@]}"; do
    local pid="${GPU_PIDS[$gpu]}"
    local task="${GPU_TASKS[$gpu]}"
    if [[ -n "$pid" ]]; then
        echo "Waiting for GPU $gpu: $task (PID: $pid)"
        wait "$pid"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU $gpu completed: $task"
    fi
done

echo ""
echo "========================================"
echo "All tasks completed!"
echo "========================================"
