#!/bin/bash

#SBATCH --job-name=inference
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

#SBATCH --nodelist=ilps-cn119


pwd
source /home/stan1/anaconda3/bin/activate llama-recipes
conda info --envs

cd /ivi/ilps/datasets/crossconst-llm/llama-codebase

port=$(( RANDOM % (50002 - 30000 + 1 ) + 30000 ))

export HF_DATASETS_CACHE="/ivi/ilps/datasets/crossconst-llm/CrossConST-LLM/.cache/datasets"
export TRANSFORMERS_CACHE="/ivi/ilps/datasets/crossconst-llm/CrossConST-LLM/.cache/models"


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
CKPT=experiments/ALMA-13B-Pretrain-PEFT-MT-${PROMPT}-4GPU
RESULT_FOLDER=${CKPT}/results
BEAM=5
GEN_MAX_TOKENS=256
BATCH_SIZE=4

mkdir -p $RESULT_FOLDER

# en-centric
PAIRS=('eng_Latn-deu_Latn' 'eng_Latn-ces_Latn' 'eng_Latn-deu_Latn' 'eng_Latn-rus_Cyrl' 'eng_Latn-zho_Hans'
       'deu_Latn-eng_Latn' 'ces_Latn-eng_Latn' 'deu_Latn-eng_Latn' 'rus_Cyrl-eng_Latn' 'zho_Hans-eng_Latn')
for i in "${!PAIRS[@]}"; do
    PAIR=${PAIRS[i]}
    SRC=${PAIR%-*}
    TGT=${PAIR#*-}

    FOLDER=/ivi/ilps/datasets/crossconst-llm/CrossConST-LLM/dataset/experiment_alma/testset/wmt22/$SRC-$TGT

    SRC_SHORT=$(convert_lang "$SRC")
    TGT_SHORT=$(convert_lang "$TGT")

    SRC_FILE=$RESULT_FOLDER/$SRC_SHORT-$TGT_SHORT/$SRC_SHORT.src
    REF_FILE=$RESULT_FOLDER/$SRC_SHORT-$TGT_SHORT/$TGT_SHORT.ref
    HPY_FILE=${RESULT_FOLDER}/$SRC_SHORT-$TGT_SHORT/$SRC_SHORT-$TGT_SHORT.hyp

    mkdir -p $RESULT_FOLDER/$SRC_SHORT-$TGT_SHORT

    cp ${FOLDER}/test.$SRC $SRC_FILE
    cp ${FOLDER}/test.$TGT $REF_FILE

    # inference
    python llama-recipes/translate_new.py --fin $SRC_FILE --fout $HPY_FILE \
            --ckpt ${CKPT} --src $SRC --tgt $TGT --prompt $PROMPT \
            --dtype bfloat16 --model $MODEL --beam $BEAM --gen_max_tokens $GEN_MAX_TOKENS \
            --batch_size $BATCH_SIZE

    # Calculate the BLEU score
    sacrebleu ${REF_FILE} -i ${HPY_FILE} -l ${SRC_SHORT}-${TGT_SHORT} > ${RESULT_FOLDER}/$SRC_SHORT-$TGT_SHORT/${SRC_SHORT}-${TGT_SHORT}_bleu.txt
    sacrebleu ${REF_FILE} -i ${HPY_FILE} -l ${SRC_SHORT}-${TGT_SHORT} -m chrf --chrf-word-order 2 > ${RESULT_FOLDER}/$SRC_SHORT-$TGT_SHORT/${SRC_SHORT}-${TGT_SHORT}_chrf.txt

    ## Calculate the COMET score
#
    comet-score -s ${SRC_FILE} -t ${HPY_FILE} -r ${REF_FILE} \
                --quiet --only_system --model_storage_path /ivi/ilps/datasets/crossconst-llm/CrossConST-LLM/.cache/comet_models \
                --model Unbabel/wmt22-comet-da \
                > ${RESULT_FOLDER}/$SRC_SHORT-$TGT_SHORT/${SRC_SHORT}-${TGT_SHORT}_wmt22_comet_da.txt

done