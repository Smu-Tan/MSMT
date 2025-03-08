# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

# For dataset details visit: https://crfm.stanford.edu/2023/03/13/alpaca.html

import copy
import json
import random

import torch
from torch.utils.data import Dataset

PROMPT_DICT = {
    "input": (
        "{input}"
    ),
}


class CLMDataset(Dataset):

    def __init__(self, dataset_config, tokenizer, partition="train", max_words=512):

        self.train_data_ratio = dataset_config.train_data_ratio
        self.valid_data_ratio = dataset_config.valid_data_ratio
        self.max_words = dataset_config.max_words
        self.tokenizer = tokenizer

        self.ann = json.load(open(dataset_config.data_path))
        num_train = int(self.train_data_ratio * len(self.ann))

        if partition == "train":
            self.ann = self.ann[:num_train]
            self.check_train_set_length(partition)
        else:
            if dataset_config.valid_data_path != "":
                print(f'Load valid data from {dataset_config.valid_data_path}')
                self.ann = json.load(open(dataset_config.valid_data_path))
                num_valid = int(self.valid_data_ratio * len(self.ann))
                self.ann = self.ann[:num_valid]
                self.check_train_set_length(partition)
            else:
                self.ann = self.ann[:100]
        

    def __len__(self):
        return len(self.ann)

    def check_train_set_length(self,partition):

        truncated = 0
        for index in range(len(self.ann)):
            ann = self.ann[index]
            
            example = PROMPT_DICT["input"].format_map(ann)
            if index==1:
                print('\n\nprint one training example: ', example)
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

        example = PROMPT_DICT["input"].format_map(ann)
        example = self.tokenizer.encode(example)
        example.append(self.tokenizer.eos_token_id)
        example = torch.tensor(example, dtype=torch.int64)
        
        # do padding
        padding = self.max_words - example.shape[0]
        if padding > 0:
            example = torch.cat((example, torch.zeros(padding, dtype=torch.int64) - 1))
        elif padding < 0:
            example = example[: self.max_words]

        labels = copy.deepcopy(example)

        # set 0 in attention_mask for pads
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