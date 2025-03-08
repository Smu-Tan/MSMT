#!/bin/bash

#SBATCH --job-name=llama
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_l40:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4



pwd
source /home/stan1/anaconda3/bin/activate llama-recipes
conda info --envs

cd /ivi/ilps/datasets/crossconst-llm/llama-codebase

port=$(( RANDOM % (50002 - 30000 + 1 ) + 30000 ))

export HF_DATASETS_CACHE="/ivi/ilps/datasets/crossconst-llm/CrossConST-LLM/.cache/datasets"
export TRANSFORMERS_CACHE="/ivi/ilps/datasets/crossconst-llm/CrossConST-LLM/.cache/models"


DATA=/ivi/ilps/datasets/crossconst-llm/CrossConST-LLM/wmt_test-flores200_dev.cs_de_ru_zh.json
PROMPT=gpt-mt
CKPT=experiments/ALMA-13B-Pretrain-PEFT-MT-${PROMPT}-4GPU
NUM_GPUS=4
MODEL=haoranxu/ALMA-13B-Pretrain

mkdir -p $CKPT
mkdir -p experiments/logs


#--low_cpu_fsdp
torchrun --nnodes=$SLURM_JOB_NUM_NODES --nproc_per_node=$SLURM_NTASKS_PER_NODE --master_addr=$(scontrol show hostname ${SLURM_NODELIST} | head -n 1) --master_port=$port llama-recipes/recipes/quickstart/finetuning/finetuning.py \
         --dataset translation_dataset --prompt_type ${PROMPT} \
         --data_path ${DATA} \
         --model_name $MODEL \
         --num_epochs 1 --batch_size_training 32 \
         --lr 1e-4 --gradient_accumulation_steps 8 \
         --use_peft --peft_method lora --output_dir ${CKPT} \
         --enable_fsdp --use_fast_kernels \
         --mixed_precision --batching_strategy 'padding' --gradient_clipping --use_wandb \
         1>experiments/logs/EXP_MMT_4GPU.out 2>experiments/logs/EXP_MMT_4GPU.err

