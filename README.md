# PLS-ZO: Projected Latent Subspace Zeroth-Order Optimization

This repository contains the implementation of **PLS-ZO: Projected Latent Subspace Zeroth-Order Optimization for Parameter-Efficient Fine-Tuning**.

PLS-ZO is a memory-efficient zeroth-order optimizer for large language model fine-tuning. It performs two-point zeroth-order gradient estimation in a low-rank projected subspace, keeps optimizer state in that latent space, and uses momentum plus diagonal preconditioning to improve stability and convergence.

## Requirements

The project was developed with:

- Python 3.10
- PyTorch 2.1.0
- Transformers 4.28.1
- CUDA 11.8

Install dependencies with:

```bash
pip install -r requirements.txt
```

The main training code is under `large_models/`.

## Core Idea

For each 2D trainable parameter matrix, PLS-ZO maintains a low-rank subspace basis `U` and `V`, samples a latent Gaussian matrix `Z0`, and estimates a scalar zeroth-order gradient with function evaluations.

The latent-space update is:

```text
g = rho * Z0
M = beta * M + (1 - beta) * g
v = (1 - gamma) * v + gamma * (g * g)
Delta = -lr * M / (sqrt(v) + lambda)
param += (U @ Delta @ V) * scale
```

Where:

- `M` is the latent momentum state.
- `v` is the elementwise second-moment state used for diagonal preconditioning.
- `lambda` is the preconditioning stabilizer.
- `U @ Delta @ V` maps the latent update back to parameter space.

The optimizer state is stored as `r x r` latent matrices instead of full parameter-shaped tensors, so the memory cost is much smaller when `gauss_rank` is small.

## Usage

Run commands from `large_models/`:

```bash
cd large_models
python run.py {ARGUMENTS}
```

Important arguments:

- `--task_name`: task name, such as `SST2`, `RTE`, `CB`, `BoolQ`, `WSC`, `WIC`, `MultiRC`, `Copa`, `ReCoRD`, `SQuAD`, or `DROP`.
- `--model_name`: Hugging Face model name or local model identifier.
- `--model_path`: optional local model path.
- `--trainer`: use `plszo_sgd` for PLS-ZO. Other supported modes include `none`, `regular`, and `zo_sgd`.
- `--num_train`, `--num_dev`, `--num_eval`: dataset sampling sizes.
- `--train_as_classification`: use classification-style loss over label words.
- `--perturbation_mode`: `two_side` is the standard PLS-ZO setting.
- `--zo_eps`: zeroth-order perturbation scale.
- `--gauss_rank`: latent subspace rank.
- `--update_interval`: subspace refresh interval.
- `--pls_beta`: latent momentum coefficient.
- `--pls_gamma`: latent second-moment coefficient.
- `--pls_lambda`: diagonal preconditioning stabilizer.
- `--pls_reset_S`: reset the second-moment state when the subspace basis is refreshed.

Parameter-efficient tuning modes are also supported:

- `--lora`
- `--prefix_tuning`
- `--prompt_tuning`

## Quick Start

The default PLS-ZO launch script is:

```bash
cd large_models
bash plszo.sh
```

You can override common settings through environment variables:

```bash
cd large_models
TASK=RTE \
MODEL=facebook/opt-1.3b \
MODEL_PATH=/path/to/opt-1.3b \
MODE=lora \
BS=16 \
EPS=1e-3 \
STEPS=20000 \
PLS_BETA=0.9 \
PLS_GAMMA=0.01 \
PLS_LAMBDA=1e-3 \
PLS_RESET_S=True \
bash plszo.sh
```

Extra `run.py` arguments can be appended to the script command:

```bash
bash plszo.sh --pls_beta 0.95 --pls_gamma 0.02
```

## Example Command

Prompt tuning OPT-1.3B on SST-2 with PLS-ZO:

```bash
cd large_models
CUDA_VISIBLE_DEVICES=0 python run.py \
  --task_name SST2 \
  --model_name facebook/opt-1.3b \
  --output_dir result/opt1.3b-SST2-prompt-plszo \
  --num_train_epochs 5 \
  --per_device_train_batch_size 16 \
  --load_best_model_at_end \
  --evaluation_strategy steps \
  --save_strategy steps \
  --save_total_limit 1 \
  --eval_steps 500 \
  --save_steps 500 \
  --max_steps 20000 \
  --logging_steps 10 \
  --num_eval 1000 \
  --num_train 1000 \
  --num_dev 500 \
  --train_as_classification \
  --perturbation_mode two_side \
  --trainer plszo_sgd \
  --train_set_seed 0 \
  --lr_scheduler_type constant \
  --prompt_tuning \
  --num_virtual_tokens 10 \
  --prompt_init_by_real_tokens \
  --learning_rate 1e-3 \
  --zo_eps 1e-2 \
  --weight_decay 0 \
  --gauss_rank 24 \
  --update_interval 1000 \
  --pls_beta 0.9 \
  --pls_gamma 0.01 \
  --pls_lambda 1e-3 \
  --pls_reset_S True
```

## Sweep Scripts

The helper scripts under `large_models/` use the `plszo` naming convention:

- `plszo.sh`: single PLS-ZO training run.
- `plszo_tasks_sweep.sh`: run multiple tasks across available GPUs.
- `plszo_gamma_sweep.sh`: sweep `PLS_GAMMA`.
- `plszo_lambda_sweep.sh`: sweep `PLS_LAMBDA`.
- `train_fsdp.sh`: example FSDP launch configured with `plszo_sgd`.

## Hyperparameter Notes

Recommended starting points:

- `pls_beta=0.9`: increase toward `0.95` for smoother momentum on larger or noisier runs.
- `pls_gamma=0.01`: use smaller values such as `0.001` for unstable early training; use larger values for faster adaptation.
- `pls_lambda=1e-3`: a stable default for diagonal preconditioning.
- `pls_reset_S=True`: recommended when the subspace basis changes.
- `gauss_rank=24`: common setting for OPT-1.3B prompt or LoRA tuning.
- `update_interval=1000`: reduce for more frequent subspace refreshes, increase for more stable long runs.

The Python defaults in `run.py` are `pls_beta=0.9`, `pls_gamma=0.01`, `pls_lambda=1e-3`, and `pls_reset_S=True`. Some shell scripts may override these values for specific experiments.

## Implementation Files

- `large_models/run.py`: argument definitions, experiment setup, and trainer construction.
- `large_models/trainer.py`: PLS-ZO training step and latent-space update implementation.
- `large_models/plszo.sh`: default PLS-ZO launch script.
- `large_models/plszo_*_sweep.sh`: sweep utilities.

The main PLS-ZO functions are:

- `zo_pls_subspace_step()`: refreshes or initializes the subspace basis, performs zeroth-order loss evaluations, and stores the latent perturbation.
- `zo_pls_subspace_update()`: updates latent momentum and second-moment states, applies diagonal preconditioning, and maps the update back to parameter space.

## Known Limitations

- `q=1` is required for the memory-efficient PLS-ZO path.
- `lr_scheduler_type=constant` is required by the implemented zeroth-order trainers.
- `gradient_accumulation_steps=1` is required for PLS-ZO.
- The implementation supports `two_side` and `one_side` perturbation modes.

## Troubleshooting

If training produces NaN values:

- Increase `pls_lambda`, for example to `1e-2`.
- Decrease `pls_gamma`, for example to `0.001`.
- Check whether the learning rate is too large.

If convergence is slow:

- Try `pls_beta=0.95`.
- Increase `pls_gamma` moderately.
- Reduce `update_interval`, for example to `500`.

If memory is still insufficient:

- Reduce `gauss_rank`.
- Reduce batch size.
- Use parameter-efficient tuning such as LoRA, prefix tuning, or prompt tuning.

## Acknowledgment

This project builds on ideas and code infrastructure from [MeZO: Fine-Tuning Language Models with Just Forward Passes](https://github.com/princeton-nlp/MeZO) and [Revisiting Zeroth-Order Optimization for Memory-Efficient LLM Fine-Tuning: A Benchmark](https://github.com/ZO-Bench/ZO-LLM/tree/main). We thank the authors for their public implementations.
