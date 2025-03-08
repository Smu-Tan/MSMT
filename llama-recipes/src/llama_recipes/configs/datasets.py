# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

from dataclasses import dataclass


@dataclass
class samsum_dataset:
    dataset: str =  "samsum_dataset"
    train_split: str = "train"
    test_split: str = "validation"
    trust_remote_code: bool = False


@dataclass
class grammar_dataset:
    dataset: str = "grammar_dataset"
    train_split: str = "src/llama_recipes/datasets/grammar_dataset/gtrain_10k.csv"
    test_split: str = "src/llama_recipes/datasets/grammar_dataset/grammar_validation.csv"


@dataclass
class alpaca_dataset:
    dataset: str = "alpaca_dataset"
    train_split: str = "train"
    test_split: str = "val"
    data_path: str = "src/llama_recipes/datasets/alpaca_data.json"

@dataclass
class custom_dataset:
    dataset: str = "custom_dataset"
    file: str = "recipes/quickstart/finetuning/datasets/custom_dataset.py"
    train_split: str = "train"
    test_split: str = "validation"
    data_path: str = ""
    
@dataclass
class llamaguard_toxicchat_dataset:
    dataset: str = "llamaguard_toxicchat_dataset"
    train_split: str = "train"
    test_split: str = "test"


@dataclass
class clm_dataset:
    dataset: str = "clm_dataset"
    train_split: str = "train"
    test_split: str = "val"
    data_path: str = ""
    valid_data_path: str = ""
    max_words: int = 512
    train_data_ratio: float = 1.0
    valid_data_ratio: float = 1.0

@dataclass
class translation_dataset:
    dataset: str = "translation_dataset"
    prompt_type: str = "gpt-mt"
    train_split: str = "train"
    test_split: str = "val"
    data_path: str = ""
    valid_data_path: str = ""
    max_words: int = 512
    train_data_ratio: float = 1.0
    valid_data_ratio: float = 1.0

@dataclass
class translation_dataset_crossconst:
    dataset: str = "translation_dataset_crossconst"
    prompt_type: str = "gpt-mt"
    train_split: str = "train"
    test_split: str = "val"
    data_path: str = ""
    valid_data_path: str = ""
    max_words: int = 512

@dataclass
class translation_dataset_ms:
    dataset: str = "translation_dataset_ms"
    prompt_type: str = "gpt-mt"
    train_split: str = "train"
    test_split: str = "val"
    valid_data_path: str = ""
    max_words: int = 512
    train_data_ratio: float = 1.0
    valid_data_ratio: float = 1.0
    multi_source_data_path: str = ""
    masked_multi_source_1lang_data_path: str = ""
    masked_multi_source_2lang_data_path: str = ""
    masked_multi_source_3lang_data_path: str = ""
    
@dataclass
class translation_dataset_msmt:
    dataset: str = "translation_dataset_msmt"
    prompt_type: str = "gpt-mt"
    train_split: str = "train"
    test_split: str = "val"
    valid_data_path: str = ""
    max_words: int = 512
    train_data_ratio: float = 1.0
    valid_data_ratio: float = 1.0
    data_folder: str = ""

@dataclass
class translation_dataset_ms_en2x:
    dataset: str = "translation_dataset_ms_en2x"
    prompt_type: str = "gpt-mt"
    train_split: str = "train"
    test_split: str = "val"
    valid_data_path: str = ""
    max_words: int = 512
    train_data_ratio: float = 1.0
    valid_data_ratio: float = 1.0
    data_folder: str = ""
    shuffle_dataset: bool = False