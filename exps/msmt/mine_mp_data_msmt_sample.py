import os
import sys
import json
from collections import defaultdict
import pandas as pd
import random
from itertools import combinations
import copy

random.seed(42)

LANGMAP = {
    'en': 'English',
    'de': 'German',
    'cs': 'Czech',
    'ru': 'Russian',
    'zh': 'Chinese',
}


def load_merged_data(input_directory):
    """Load merged translation data from the specified input directory."""
    print('---> Loading merged data...')
    data = defaultdict(lambda: defaultdict(str))  # {en_sentence: {lang_pair: translation}}
    language_pairs = [d for d in os.listdir(input_directory) if os.path.isdir(os.path.join(input_directory, d))]
    languages = list(set('-'.join(language_pairs).split('-')))
    languages.remove('en')
    df = pd.DataFrame(0, columns=languages, index=['en'])
    count = 0 
    for lang_pair in language_pairs:
        sub_dir = os.path.join(input_directory, lang_pair)
        source_lang, target_lang = lang_pair.split('-')

        if source_lang=='en':
            target_lang = target_lang
        else:
            target_lang = source_lang
            source_lang = 'en'

        source_file_path = os.path.join(sub_dir, f'merged.{source_lang}')
        target_file_path = os.path.join(sub_dir, f'merged.{target_lang}')

        # Ensure both merged files exist
        if not os.path.exists(source_file_path) or not os.path.exists(target_file_path):
            print(f"Warning: Merged files for {lang_pair} are missing in {sub_dir}. Skipping.")
            continue

        with open(source_file_path, 'r', encoding='utf-8') as src_file, open(target_file_path, 'r', encoding='utf-8') as tgt_file:
            source_lines = src_file.readlines()
            target_lines = tgt_file.readlines()

            # Ensure both files have the same number of lines
            if len(source_lines) != len(target_lines):
                print(f"Warning: Mismatched line count in files for {lang_pair}. Skipping.")
                continue

            for src_line, tgt_line in zip(source_lines, target_lines):
                src_line = src_line.strip()
                tgt_line = tgt_line.strip()
                if src_line:  # Avoid empty lines
                    data[src_line][lang_pair] = tgt_line
                    df[target_lang][source_lang] += 1
                    count+=1

        print(f'For {lang_pair}, loaded {count} sentences.')
        count=0
    print(f"Loaded data for {len(data)} English sentences.")

    return data,df

def mine_multi_parallel_old(data):
    """Mine multi-parallel data from the loaded dataset."""
    print('\n---> Mining Multi-Parallel data...')
    multi_parallel_4 = []  # All 4 languages
    multi_parallel_3 = []  # Exactly 3 languages
    multi_parallel_2 = []  # Exactly 2 languages

    for en_sentence, translations in data.items():
        num_languages = len(translations)

        if num_languages == 4:
            multi_parallel_4.append((en_sentence, translations))
        elif num_languages == 3:
            multi_parallel_3.append((en_sentence, translations))
        elif num_languages == 2:
            multi_parallel_2.append((en_sentence, translations))
    
    print(f"Found {len(multi_parallel_4)} sentences in all 4 languages.")
    print(f"Found {len(multi_parallel_3)} sentences in exactly 3 languages.")
    print(f"Found {len(multi_parallel_2)} sentences in exactly 2 languages.")
    
    return multi_parallel_4, multi_parallel_3, multi_parallel_2


def mine_multi_parallel(data,df):
    """Mine multi-parallel data from the loaded dataset."""
    print('\n---> Mining Multi-Parallel data...')
    multi_parallel_4 = []  # All 4 languages
    multi_parallel_3 = []  # Exactly 3 languages
    multi_parallel_2 = []  # Exactly 2 languages

    df_mp_4 = df * 0
    df_mp_3 = df * 0
    df_mp_2 = df * 0

    for en_sentence, translations in data.items():
        num_languages = len(translations)
        
        if num_languages == 4:
            multi_parallel_4.append((en_sentence, translations))
            for lp in list(translations.keys()):
                src,tgt = lp.split('-')
                df_mp_4[src][tgt]+=1

        elif num_languages == 3:
            multi_parallel_3.append((en_sentence, translations))
            for lp in list(translations.keys()):
                src,tgt = lp.split('-')
                df_mp_3[src][tgt]+=1

        elif num_languages == 2:
            multi_parallel_2.append((en_sentence, translations))
            src,tgt = list(translations.keys()).split('-')
            df_mp_2[src][tgt]+=1
            print(src,tgt)
    
    print(f"Found {len(multi_parallel_4)} sentences in all 4 languages.")
    print(f"Found {len(multi_parallel_3)} sentences in exactly 3 languages.")
    print(f"Found {len(multi_parallel_2)} sentences in exactly 2 languages.")
    
    return multi_parallel_4, multi_parallel_3, multi_parallel_2,df_mp_4,df_mp_3,df_mp_2

def save_mined_data(output_directory, multi_parallel_4, multi_parallel_3, multi_parallel_2):
    """Save the mined multi-parallel data to the specified output directory."""
    os.makedirs(output_directory, exist_ok=True)

    # Helper function to save data
    def save_to_file(data_list, filename):
        if data_list:  # Check if the list is not empty
            with open(os.path.join(output_directory, filename), 'w', encoding='utf-8') as f:
                for en_sentence, translations in data_list:
                    f.write(f"en: {en_sentence}\n")
                    for lang_pair, translation in translations.items():
                        src,tgt=lang_pair.split('-')
                        if src=='en':
                            lang = tgt
                        elif tgt=='en': 
                            lang = src
                        f.write(f"{lang}: {translation}\n")
                    f.write("\n")

    # Save mined data
    save_to_file(multi_parallel_4, 'multi_parallel_4.txt')
    save_to_file(multi_parallel_3, 'multi_parallel_3.txt')
    save_to_file(multi_parallel_2, 'multi_parallel_2.txt')

    print(f"Mined data saved to {output_directory}")

def random_order(translations):
    languages = [LANGMAP[lp.split('-')[0]] for lp in translations.keys()]
    sentences = [LANGMAP[lp.split('-')[0]]+': '+sent for lp,sent in translations.items()]
    
    indices = list(range(len(languages)))
    random.shuffle(indices) # Shuffle the indices
    
    languages = [languages[i] for i in indices]
    sentences = [sentences[i] for i in indices]
    return languages,sentences

def save_file(save_path, save_name, save_list):
    outfile = open(os.path.join(save_path, save_name+'.json'), "w")
    json.dump(save_list, outfile, ensure_ascii=False, indent=2)
    print(f'{save_name} dataset ({len(save_list)} sentences) saved to {os.path.join(save_path, save_name)}')
    return

def sample(sample_ratio, res, sampled_indices=None):
    sample_size = int(sample_ratio * len(res))

    if not sampled_indices:
        sampled_indices = random.sample(range(len(res)), sample_size)
    
    sampled = [res[i] for i in sampled_indices]
    
    return sampled,sampled_indices

def save_mp4_data_vanilla(save_vanilla_path,multi_parallel_4,langs):
    """Save the multi_parallel_4 Vanilla data to the specified output directory."""

    print('\n---> Building Multi-Parallel Vanilla data...')
    os.makedirs(save_vanilla_path, exist_ok=True)
    res = []

    res_en2x = []
    for lang in langs:
        src = 'en'
        tgt = lang

        # format
        for en_sentence, translations in multi_parallel_4:

            # en2x
            tmp = {}
            tmp["input"] = en_sentence
            tmp["input_lang"] = LANGMAP[src]
            tmp["output"] = translations[tgt+'-en']
            tmp["output_lang"] = LANGMAP[tgt]
            res.append(tmp)
            res_en2x.append(tmp)

            # x2en
            tmp = {}
            tmp["input"] = translations[tgt+'-en']
            tmp["input_lang"] = LANGMAP[tgt]
            tmp["output"] = en_sentence
            tmp["output_lang"] = LANGMAP[src]
            res.append(tmp)

    random.shuffle(res)

    save_file(save_vanilla_path, 'MP4', res)
    return res_en2x

def build_mp4_multi_source_target_dataset(save_mp4_multi_source_path, multi_parallel_4):
    
    print('\n---> Building Multi-Source/Target-4 data using MP4...')
    os.makedirs(save_mp4_multi_source_path, exist_ok=True)
    res_x2en = []
    res_en2x = []
    
    for en_sentence, translations in multi_parallel_4:
        # x2en (multi-source)
        tmp = {}
        languages,sentences = random_order(translations) # randomly order
        tmp["input"] = '\n'.join(sentences)
        tmp["input_lang"] = ','.join(languages)
        tmp["output"] = 'English: '+ en_sentence
        tmp["output_lang"] = 'English'
        res_x2en.append(tmp)

        # en2x (multi-target)
        tmp = {}
        languages,sentences = random_order(translations) # randomly order
        tmp["input"] = 'English: '+ en_sentence
        tmp["input_lang"] = 'English'
        tmp["output"] = '\n'.join(sentences)
        tmp["output_lang"] = ','.join(languages)
        res_en2x.append(tmp)

    save_file(save_mp4_multi_source_path, 'Multi-Source', res_x2en)
    save_file(save_mp4_multi_source_path, 'Multi-Target', res_en2x)

    return

def get_masked_data(ms_data, mt_data, mask_langs):
    # generate masked data
    res_x2en = []
    res_en2x = []
    for en_sentence, translations in ms_data:
        # x2en (multi-source)
        tmp = {}
        languages,sentences = random_order(translations)
        remove_masked_languages = [i for i in languages if i not in [LANGMAP[i] for i in mask_langs]]
        tmp["input"] = '\n'.join(sentences)
        tmp["input_lang"] = ','.join(remove_masked_languages)
        tmp["output"] = 'English: ' + en_sentence
        tmp["output_lang"] = 'English'
        tmp["masked_lang"] = ','.join([LANGMAP[i] for i in mask_langs])
        res_x2en.append(tmp)

    for en_sentence, translations in mt_data:
        # en2x (multi-target)
        tmp = {}
        languages,sentences = random_order(translations)
        remove_masked_languages = [i for i in languages if i not in [LANGMAP[i] for i in mask_langs]]
        tmp["input"] = 'English: ' + en_sentence
        tmp["input_lang"] = 'English'
        tmp["output"] = '\n'.join(sentences)
        tmp["output_lang"] = ','.join(remove_masked_languages)
        tmp["masked_lang"] = ','.join([LANGMAP[i] for i in mask_langs])
        res_en2x.append(tmp)

    return res_x2en,res_en2x

def build_masked_mp4_multi_source_target_dataset(save_masked_path,
                             multi_parallel_4, num_mask_lang, langs, sample_ratio):
    print(f'\n---> Building Masked Multi-Source/Target dataset (mask {num_mask_lang} lang)...')
    os.makedirs(save_masked_path, exist_ok=True)
    
    assert 1<= num_mask_lang < 4
    # step1: Generate mask language combinations according to num_mask_lang
    # e.g.: if num_mask_lang=1, then mask_lang_list=['ru', 'cs', 'de', 'zh']
    # if num_mask_lang=2, then mask_lang_list=[['ru', 'cs'], ['ru', 'de'], ['ru', 'zh'], ...]
    mask_lang_list = list(combinations(langs, num_mask_lang))

    # step2: mask data according to mask_lang_list
    masked_ms_data = []
    masked_mt_data = []
    for mask_langs in mask_lang_list:
        # Mask the translations in multi_parallel_4 for the current mask_langs
        temp_ms,temp_mt = [],[]
        for en_sentence, translations in multi_parallel_4:
            # Create a copy of the translations dictionary
            masked_translations = {lp: text for lp, text in translations.items()if lp.split('-')[0] not in mask_langs}
            temp_ms.append((en_sentence, masked_translations))
            masked_translations = {lp: text for lp, text in translations.items()if lp.split('-')[0] not in mask_langs}
            temp_mt.append((en_sentence, masked_translations))
        # Generate multi-source and -target data with the masked translations
        masked_ms, masked_mt = get_masked_data(temp_ms, temp_mt, mask_langs) 
        masked_ms_data.extend(masked_ms)
        masked_mt_data.extend(masked_mt)


    print(f'Original Masked-Multi-Source-{num_mask_lang}lang is {len(masked_ms_data)} ')
    print(f'Original Masked-Multi-Target-{num_mask_lang}lang is {len(masked_mt_data)} ')

    masked_ms_data, sampled_indices = sample(sample_ratio, masked_ms_data)
    masked_mt_data, _ = sample(sample_ratio, masked_mt_data, sampled_indices)

    assert sampled_indices == _

    print(f'Sampled Masked-Multi-Source-{num_mask_lang}lang is {len(masked_ms_data)}, sample ratio = {sample_ratio}')
    print(f'Sampled Masked-Multi-Target-{num_mask_lang}lang is {len(masked_mt_data)}, sample ratio = {sample_ratio}')


    save_file(save_masked_path, f'Masked-Multi-Source-{num_mask_lang}lang', masked_ms_data)
    save_file(save_masked_path, f'Masked-Multi-Target-{num_mask_lang}lang', masked_mt_data)
    return 


def main(input_directory,output_directory,save_mp_path,sample_ratio):
    # Step1: Load merged data from the input directory
    data,df = load_merged_data(input_directory)
    print('\nmerged_data:\n',df)

    # Step2: Mine multi-parallel data and Save
    multi_parallel_4, multi_parallel_3, multi_parallel_2,df_mp_4,df_mp_3,df_mp_2 = mine_multi_parallel(data,df)
    print('\nmulti_parallel_4:\n',df_mp_4)
    print('\nmulti_parallel_3:\n',df_mp_3)
    print('\nmulti_parallel_2:\n',df_mp_2)
    # Save the mined data to the output directory
    save_mined_data(output_directory, multi_parallel_4, multi_parallel_3, multi_parallel_2)
    

    # Step3: Save multi_parallel_4 Vanilla data
    langs = df.columns
    mp4_en2x = save_mp4_data_vanilla(save_mp_path,multi_parallel_4,langs)

    # Step4: Building Multi-Source Vanilla data
    build_mp4_multi_source_target_dataset(save_mp_path, multi_parallel_4)

    # Step5: 
    for num_mask_lang in range(1,4):
        if num_mask_lang ==3:
            sample_ratio = 1.0

        build_masked_mp4_multi_source_target_dataset(save_mp_path, multi_parallel_4, 
                                 num_mask_lang, langs,sample_ratio)
    
    return


if __name__ == "__main__":
    # Check if the script received the required arguments
    if len(sys.argv) != 5:
        print("Usage: python mine_multi_parallel_data.py <input_directory> <output_directory>")
        sys.exit(1)

    # Get the input and output directory paths from command line arguments
    input_directory = sys.argv[1]
    output_directory = sys.argv[2]
    save_mp_path = sys.argv[3]
    sample_ratio = float(sys.argv[4])
    
    main(input_directory,
         output_directory,
         save_mp_path,
         sample_ratio
         )
