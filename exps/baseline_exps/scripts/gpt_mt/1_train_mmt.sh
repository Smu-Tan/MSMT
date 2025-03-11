#!/bin/bash

#SBATCH --job-name=gpt_mt
#SBATCH --mem=240G
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8


pwd
source /home/stan1/anaconda3/bin/activate llama-recipes
conda info --envs

HOME_DIR=/ivi/ilps/datasets/shaomu/MSMT/MSMT
cd $HOME_DIR


mkdir -p .cache/datasets
mkdir -p .cache/models
export WANDB_PROJECT=MSMT
export HF_DATASETS_CACHE=.cache/datasets
export TRANSFORMERS_CACHE=.cache/models


PROMPT=gpt-mt
NUM_GPUS=4
MODEL=haoranxu/ALMA-13B-Pretrain
EXP_DIR=exps/baseline_exps/scripts/gpt_mt
DATA=data/wmt_test-flores200_dev.cs_de_ru_zh.json
CKPT=$EXP_DIR/checkpoints/ALMA-13B-Pretrain-PEFT-MT-${PROMPT}-8GPU
LOG_DIR=$EXP_DIR/logs
mkdir -p $CKPT
mkdir -p $LOG_DIR


port=$(( RANDOM % (50002 - 30000 + 1 ) + 30000 ))
export WANDB_RUN_NAME=ALMA-13B-Pretrain-PEFT-MT-${PROMPT}-8GPU
FINETUNING_CODE=llama-recipes/recipes/quickstart/finetuning/finetuning_mmt.py

torchrun --nnodes=$SLURM_JOB_NUM_NODES \
         --nproc_per_node=$SLURM_NTASKS_PER_NODE \
         --master_addr=$(scontrol show hostname ${SLURM_NODELIST} | head -n 1) \
         --master_port=$port $FINETUNING_CODE \
         --dataset translation_dataset \
         --prompt_type $PROMPT \
         --data_path $DATA \
         --model_name $MODEL \
         --num_epochs 1 \
         --batch_size_training 48 \
         --lr 1e-4 \
         --gradient_accumulation_steps 1 \
         --use_peft --peft_method lora --output_dir ${CKPT} \
         --enable_fsdp --use_fast_kernels \
         --mixed_precision \
         --batching_strategy 'padding' \
         --gradient_clipping \
         --use_cosine_schedule_with_warmup --warmup_ratio 0.01 --save_metrics \
         --use_wandb \
         1>$LOG_DIR/MMT_8GPU.out 2>$LOG_DIR/MMT_8GPU.err

