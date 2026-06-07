MODEL=${MODEL:-facebook/opt-1.3b}
MODEL_NAME=(${MODEL//\// })
MODEL_NAME="${MODEL_NAME[-1]}"

# export HF_ENDPOINT=https://hf-mirror.com
export WANDB_DISABLED=true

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
TASK=${TASK:-RTE}
MODEL_PATH=${MODEL_PATH:-/home/xxx/workspace/model/opt-1.3b}

BS=${BS:-16}
EPS=${EPS:-1e-3}
TRAIN=${TRAIN:-1000}
DEV=${DEV:-500}
EVAL=${EVAL:-1000}
STEPS=${STEPS:-20000}
EVAL_STEPS=${EVAL_STEPS:-500}
SAVE_STEPS=${SAVE_STEPS:-500}

MODE=${MODE:-lora}
EXTRA_ARGS=""
if [ "$MODE" == "prefix" ]; then
    EXTRA_ARGS="--prefix_tuning --num_prefix 5 --no_reparam --prefix_init_by_real_act"
elif [ "$MODE" == "lora" ]; then
    EXTRA_ARGS="--lora --lora_r 8 --lora_alpha 16"
elif [ "$MODE" == "prompt" ]; then
    EXTRA_ARGS="--prompt_tuning --num_virtual_tokens 10 --prompt_init_by_real_tokens"
fi

LR=1e-5
SEED=0
Trainer=plszo_sgd

# PLS-ZO hyperparameters (only used when Trainer=plszo_sgd)
PLS_BETA=${PLS_BETA:-0.9}       #defalt=0.9
PLS_GAMMA=${PLS_GAMMA:-0.99}    #defalt=0.01
PLS_LAMBDA=${PLS_LAMBDA:-0}  #defalt=1e-3
PLS_RESET_S=${PLS_RESET_S:-False}    #defalt=True,False

case $TASK in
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
    *)
        TASK_ARGS=""
        ;;
esac


# TAG=$Trainer-$MODE-$STEPS-$BS-$LR-$EPS-$SEED
TAG=$Trainer-$TASK-0-$MODEL_NAME-OPTIM_$MODE-STEP$STEPS-adamw-LR$LR-ZOEPS$EPS-T1000-gauss_rank24-Q1-bs$BS-PLSbeta$PLS_BETA-gamma$PLS_GAMMA-lambda$PLS_LAMBDA-resetS$PLS_RESET_S
OUTPUT_DIR="result/$TASK/$MODEL_NAME/$MODE/$Trainer/v1/$TAG"
# OUTPUT_DIR="result/$MODE/$TASK-${MODEL_NAME}-$TAG"
RESULT_FILE="${OUTPUT_DIR}/results.json"
LOG_FILE="${OUTPUT_DIR}/training.log"

mkdir -p "$OUTPUT_DIR"

# Build PLS-ZO args if needed
PLS_ARGS=""
if [ "$Trainer" == "plszo_sgd" ]; then
    PLS_ARGS="--pls_beta $PLS_BETA --pls_gamma $PLS_GAMMA --pls_lambda $PLS_LAMBDA --pls_reset_S $PLS_RESET_S"
fi

python run.py \
    --task_name=$TASK \
    --model_name=$MODEL \
    --model_path $MODEL_PATH \
    --train_set_seed $SEED --num_train $TRAIN --num_dev $DEV --num_eval $EVAL --logging_steps 10 \
    --max_steps $STEPS \
    --trainer $Trainer \
    --output_dir $OUTPUT_DIR --result_file $RESULT_FILE \
    --learning_rate $LR --zo_eps $EPS --per_device_train_batch_size $BS --lr_scheduler_type "constant" \
    --load_best_model_at_end --evaluation_strategy steps --save_strategy steps --save_total_limit 1 \
    --eval_steps $EVAL_STEPS --save_steps $SAVE_STEPS \
    --train_as_classification \
    --num_train_epochs=5    \
    --perturbation_mode=two_side \
    --weight_decay=0 --gauss_rank=24 --update_interval=1000 \
    --report_to tensorboard \
    $EXTRA_ARGS \
    $PLS_ARGS \
    $TASK_ARGS \
    "$@" 2>&1 | tee >(grep -v "s/it\|%|" > "$LOG_FILE")

echo ""
echo "========================================"
echo "Training completed!"
echo "Log saved to: $LOG_FILE"
echo "========================================"
