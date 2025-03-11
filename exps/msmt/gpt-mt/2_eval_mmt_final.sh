#!/bin/bash

#SBATCH --job-name=gpt_mt
#SBATCH --mem=32G
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -a 0-9%8   # Job array with indices 0-9, max 8 concurrent jobs
#SBATCH --dependency=afterany:152928 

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

convert_lang() {
  local lang="$1"
  case "$lang" in
    eng_Latn) echo "en" ;;
    deu_Latn) echo "de" ;;
    ces_Latn) echo "cs" ;;
    rus_Cyrl) echo "ru" ;;
    zho_Hans) echo "zh" ;;
    *) echo "Unknown" ;;
  esac
}

PROMPT=gpt-mt
MODEL=haoranxu/ALMA-13B-Pretrain
EXP_DIR=exps/msmt/gpt-mt
CKPT=exps/msmt/gpt-mt/checkpoints/ALMA-13B-Pretrain-PEFT-MT-gpt-mt-MSMT-Sample-0.1/Masked-Multi-Source-Target-3lang/step_115
RESULT_FOLDER=${CKPT}/results
LOG_DIR=$EXP_DIR/logs

BEAM=5
GEN_MAX_TOKENS=256
BATCH_SIZE=4

mkdir -p $RESULT_FOLDER

# Define all language pairs
declare -a PAIRS=(
  'eng_Latn-deu_Latn' 
  'eng_Latn-ces_Latn' 
  'eng_Latn-deu_Latn' 
  'eng_Latn-rus_Cyrl' 
  'eng_Latn-zho_Hans'
  'deu_Latn-eng_Latn' 
  'ces_Latn-eng_Latn' 
  'deu_Latn-eng_Latn' 
  'rus_Cyrl-eng_Latn' 
  'zho_Hans-eng_Latn'
)

# Get the current array task ID
TASK_ID=$SLURM_ARRAY_TASK_ID
PAIR=${PAIRS[$TASK_ID]}

# Process just one pair based on the array task ID
SRC=${PAIR%-*}
TGT=${PAIR#*-}

FOLDER=data/testset/wmt22/$SRC-$TGT

SRC_SHORT=$(convert_lang "$SRC")
TGT_SHORT=$(convert_lang "$TGT")

SRC_FILE=$RESULT_FOLDER/$SRC_SHORT-$TGT_SHORT/$SRC_SHORT.src
REF_FILE=$RESULT_FOLDER/$SRC_SHORT-$TGT_SHORT/$TGT_SHORT.ref
HPY_FILE=${RESULT_FOLDER}/$SRC_SHORT-$TGT_SHORT/$SRC_SHORT-$TGT_SHORT.hyp

mkdir -p $RESULT_FOLDER/$SRC_SHORT-$TGT_SHORT

cp ${FOLDER}/test.$SRC $SRC_FILE
cp ${FOLDER}/test.$TGT $REF_FILE

# Log which pair is being processed
echo "Processing language pair $PAIR (Array job $TASK_ID)"

# inference
python llama-recipes/translate_new.py --fin $SRC_FILE --fout $HPY_FILE \
        --ckpt ${CKPT} --src $SRC --tgt $TGT --prompt $PROMPT \
        --dtype bfloat16 --model $MODEL --beam $BEAM --gen_max_tokens $GEN_MAX_TOKENS \
        --batch_size $BATCH_SIZE

# Calculate the BLEU score
sacrebleu ${REF_FILE} -i ${HPY_FILE} -l ${SRC_SHORT}-${TGT_SHORT} > ${RESULT_FOLDER}/$SRC_SHORT-$TGT_SHORT/${SRC_SHORT}-${TGT_SHORT}_bleu.txt
sacrebleu ${REF_FILE} -i ${HPY_FILE} -l ${SRC_SHORT}-${TGT_SHORT} -m chrf --chrf-word-order 2 > ${RESULT_FOLDER}/$SRC_SHORT-$TGT_SHORT/${SRC_SHORT}-${TGT_SHORT}_chrf.txt

# Calculate the COMET score
comet-score -s ${SRC_FILE} -t ${HPY_FILE} -r ${REF_FILE} \
            --quiet --only_system --model_storage_path $TRANSFORMERS_CACHE \
            --model Unbabel/wmt22-comet-da \
            > ${RESULT_FOLDER}/$SRC_SHORT-$TGT_SHORT/${SRC_SHORT}-${TGT_SHORT}_wmt22_comet_da.txt