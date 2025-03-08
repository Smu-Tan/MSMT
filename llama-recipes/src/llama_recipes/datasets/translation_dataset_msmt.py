# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

# For dataset details visit: https://crfm.stanford.edu/2023/03/13/alpaca.html

import copy
import json
import random

import torch
from torch.utils.data import Dataset

PROMPT_DICT = {
    "prompt_input_gpt-mt_src2tgt": (
        "Translate this from {input_lang} to {output_lang}:\n{input}\n"
    ),
    
}


class InstructionDataset(Dataset):

    def __init__(self, dataset_config, tokenizer, split="train", curriculum=None):

        self.train_data_ratio = dataset_config.train_data_ratio
        self.valid_data_ratio = dataset_config.valid_data_ratio
        self.max_words = dataset_config.max_words
        self.tokenizer = tokenizer
        self.prompt_type = dataset_config.prompt_type

        if split == "train":
            # same as baseline
            if curriculum == None:
                data_path = dataset_config.data_folder+'/baseline.json'
                self.ann = json.load(open(data_path))
                print(f'Loading baseline dataset from {dataset_config.data_folder}/baseline.json')
            else:
                if curriculum == 'multi_source_target':
                    ms_data_path = dataset_config.data_folder+'/Multi-Source.json'
                    mt_data_path = dataset_config.data_folder+'/Multi-Target.json'
                elif curriculum == 'masked_multi_source_target_1lang':
                    ms_data_path = dataset_config.data_folder+'/Masked-Multi-Source-1lang.json'
                    mt_data_path = dataset_config.data_folder+'/Masked-Multi-Target-1lang.json'
                elif curriculum == 'masked_multi_source_target_2lang':
                    ms_data_path = dataset_config.data_folder+'/Masked-Multi-Source-2lang.json'
                    mt_data_path = dataset_config.data_folder+'/Masked-Multi-Target-2lang.json'
                elif curriculum == 'masked_multi_source_target_3lang':
                    ms_data_path = dataset_config.data_folder+'/Masked-Multi-Source-3lang.json'
                    mt_data_path = dataset_config.data_folder+'/Masked-Multi-Target-3lang.json'
                else:
                    raise(ValueError("curriculum is not correct."))
                ms_data = json.load(open(ms_data_path))
                mt_data = json.load(open(mt_data_path))
                assert len(ms_data) == len(mt_data)
                self.ann = [item for pair in zip(ms_data, mt_data) for item in pair] # merge ms mt files

            num_train = int(self.train_data_ratio * len(self.ann))
            self.ann = self.ann[:num_train]
            self.check_train_set_length(split)

        else:
            if dataset_config.valid_data_path != "":
                print(f'Load valid data from {dataset_config.valid_data_path}')
                self.ann = json.load(open(dataset_config.valid_data_path))
                num_valid = int(self.valid_data_ratio * len(self.ann))
                self.ann = self.ann[:num_valid]
                self.check_train_set_length(split)
            else:
                raise(ValueError("No valid set is provided."))
                #self.ann = self.ann[:100]
            
        #else:
        #    print(f'now, partition is {split}')
        #    raise(ValueError("Partition can only be train or test."))
        

    def __len__(self):
        return len(self.ann)

    def check_train_set_length(self,partition):

        truncated = 0
        for index in range(len(self.ann)):
            ann = self.ann[index]
            if self.prompt_type == "random":
                prompt_type = random.choice(["gpt-mt", "t-enc", "t-dec", "s-enc-t-enc", "s-enc-t-dec"])
            else:
                prompt_type = self.prompt_type

            ## src -> tgt
            # prepare prompt (prompt + src sentence) and example (prompt + tgt sentence)
            prompt = PROMPT_DICT["prompt_input_{}_src2tgt".format(prompt_type)].format_map(ann)
            example = prompt + ann["output"]
            if index==1:
                print('\n\nprint one training example: ', example)
            prompt = torch.tensor(self.tokenizer.encode(prompt), dtype=torch.int64)
            example = self.tokenizer.encode(example)
            example.append(self.tokenizer.eos_token_id)
            example = torch.tensor(example, dtype=torch.int64)

            # do padding
            padding = self.max_words - example.shape[0]
            if padding > 0:
                example = torch.cat((example, torch.zeros(padding, dtype=torch.int64) - 1))
            elif padding < 0:
                example = example[: self.max_words]
                truncated+=1

        if truncated!=0:
            print(f'---> found {truncated} truncated sentences for {partition} set, ratio = {truncated/len(self.ann)}.')
        else:
            print(f'---> no truncated sentences found for {partition} set.')
        return

    def __getitem__(self, index):
        IGNORE_INDEX = -100  # The default setting in CrossEntropyLoss

        ann = self.ann[index]
        sample = {}

        prompt_type = self.prompt_type

        ## src -> tgt
        # prepare prompt (prompt + src sentence) and example (prompt + tgt sentence)
        prompt = PROMPT_DICT["prompt_input_{}_src2tgt".format(prompt_type)].format_map(ann)
        example = prompt + ann["output"]
        prompt = torch.tensor(self.tokenizer.encode(prompt), dtype=torch.int64)
        example = self.tokenizer.encode(example)
        example.append(self.tokenizer.eos_token_id)
        example = torch.tensor(example, dtype=torch.int64)
        
        # do padding
        padding = self.max_words - example.shape[0]
        if padding > 0:
            example = torch.cat((example, torch.zeros(padding, dtype=torch.int64) - 1))
        elif padding < 0:
            example = example[: self.max_words]

        # labels are tgt sentence part, thus we ignore prompt for loss computing [IMPORTANT]
        # mask prompt part from labels
        labels = copy.deepcopy(example)
        labels[: len(prompt)] = -1

        # set 0 in attention_mask for prompts and pads
        example_mask = example.ge(0)
        label_mask = labels.ge(0)
        example[~example_mask] = 0
        labels[~label_mask] = IGNORE_INDEX
        example_mask = example_mask.float()
        label_mask = label_mask.float()
        sample["input_ids"] = example.tolist()
        sample["labels"] = labels.tolist()
        sample["attention_mask"] = example_mask.tolist()

        return sample