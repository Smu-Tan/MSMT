# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

from collections import Counter
import os

import dataclasses
import fire
import random
import torch
import torch.optim as optim
from peft import get_peft_model, PeftModel
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy
)

from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload
from torch.optim.lr_scheduler import StepLR
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    LlamaForCausalLM,
    LlamaConfig,
)
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from llama_recipes.configs import fsdp_config as FSDP_CONFIG
from llama_recipes.configs import train_config as TRAIN_CONFIG
from llama_recipes.configs import quantization_config  as QUANTIZATION_CONFIG
from llama_recipes.data.concatenator import ConcatDataset
from llama_recipes.policies import AnyPrecisionAdamW, apply_fsdp_checkpointing

from llama_recipes.utils import fsdp_auto_wrap_policy
from llama_recipes.utils.config_utils import (
    update_config,
    generate_peft_config,
    generate_dataset_config,
    get_dataloader_kwargs,
)
from llama_recipes.utils.dataset_utils import get_preprocessed_dataset_msmt

from llama_recipes.utils.fsdp_utils import hsdp_device_mesh
from llama_recipes.utils.train_utils_mmt_msmt import (
    train,
    freeze_transformer_layers,
    setup,
    setup_environ_flags,
    clear_gpu_cache,
    print_model_size,
    get_policies,
)
from accelerate.utils import is_xpu_available
from warnings import warn

def setup_wandb(train_config, fsdp_config, **kwargs):
    try:
        import wandb
    except ImportError:
        raise ImportError(
            "You are trying to use wandb which is not currently installed. "
            "Please install it using pip install wandb"
        )
    from llama_recipes.configs import wandb_config as WANDB_CONFIG
    wandb_config = WANDB_CONFIG()
    update_config(wandb_config, **kwargs)
    init_dict = dataclasses.asdict(wandb_config)
    run = wandb.init(**init_dict)
    run.config.update(train_config)
    run.config.update(fsdp_config, allow_val_change=True)
    return run

def main(**kwargs):
    # Update the configuration for the training and sharding process
    train_config, fsdp_config = TRAIN_CONFIG(), FSDP_CONFIG()
    update_config((train_config, fsdp_config), **kwargs)
    # Set the seeds for reproducibility
    if is_xpu_available():
        torch.xpu.manual_seed(train_config.seed)
    torch.manual_seed(train_config.seed)
    random.seed(train_config.seed)

    print(f"--> seed = {train_config.seed}")


    if train_config.enable_fsdp:
        setup()
        # torchrun specific
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])

    if torch.distributed.is_initialized():
        if is_xpu_available():
            torch.xpu.set_device(local_rank)
        elif torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        clear_gpu_cache(local_rank)
        setup_environ_flags(rank)

    wandb_run = None

    if train_config.use_wandb:
        if not train_config.enable_fsdp or rank==0:
            wandb_run = setup_wandb(train_config, fsdp_config, **kwargs)
    
    #setting quantization configs
    bnb_config = None
    if train_config.quantization:
        if type(train_config.quantization) == type(True):
            warn("Quantization (--quantization) is a boolean, please specify quantization as '4bit' or '8bit'. Defaulting to '8bit' but this might change in the future.", FutureWarning)
            train_config.quantization = "8bit"

        if train_config.quantization == "8bit" and train_config.enable_fsdp:
            raise ValueError("8bit quantization is not supported with FSDP, please use 4bit quantization")

        quant_config = QUANTIZATION_CONFIG()
        update_config(quant_config, **kwargs)
        bnb_config = quant_config.create_bnb_config(train_config.quantization)

    # Load the pre-trained model and setup its configuration
    use_cache = False if train_config.enable_fsdp else None
    model = LlamaForCausalLM.from_pretrained(
        train_config.model_name,
        quantization_config=bnb_config,
        use_cache=use_cache,
        attn_implementation="sdpa" if train_config.use_fast_kernels else None,
        device_map="auto" if train_config.quantization and not train_config.enable_fsdp else None,
        torch_dtype=torch.float16 if train_config.use_fp16 else torch.bfloat16,
    )

    # Load the tokenizer and add special tokens
    tokenizer = AutoTokenizer.from_pretrained(train_config.model_name if train_config.tokenizer_name is None else train_config.tokenizer_name)
    tokenizer.pad_token_id = tokenizer.eos_token_id

    # If there is a mismatch between tokenizer vocab size and embedding matrix,
    # throw a warning and then expand the embedding matrix
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        print("WARNING: Resizing the embedding matrix to match the tokenizer vocab size.")
        model.resize_token_embeddings(len(tokenizer))

    print_model_size(model, train_config, rank if train_config.enable_fsdp else 0)

    # Convert the model to bfloat16 if fsdp and pure_bf16 is enabled
    if train_config.enable_fsdp and fsdp_config.pure_bf16 and not train_config.quantization:
        model.to(torch.bfloat16)
        
    if train_config.use_peft:
        # Load the pre-trained peft model checkpoint and setup its configuration
        if train_config.from_peft_checkpoint:
            model = PeftModel.from_pretrained(model, train_config.from_peft_checkpoint, is_trainable=True)
            peft_config = model.peft_config()
        # Generate the peft config and start fine-tuning from original model
        else:
            peft_config = generate_peft_config(train_config, kwargs)
            model = get_peft_model(model, peft_config)
        if wandb_run:
            wandb_run.config.update(peft_config)
        model.print_trainable_parameters()

    hsdp_device_mesh_plan = None
    if fsdp_config.hsdp and fsdp_config.sharding_strategy == ShardingStrategy.HYBRID_SHARD:
        hsdp_device_mesh_plan = hsdp_device_mesh(replica_group_size=fsdp_config.replica_group_size, sharding_group_size=fsdp_config.sharding_group_size)
        print("HSDP device mesh is ready")

    #setting up FSDP if enable_fsdp is enabled
    if train_config.enable_fsdp:
        if not train_config.use_peft and train_config.freeze_layers:
            freeze_transformer_layers(model, train_config.num_freeze_layers)

        mixed_precision_policy, wrapping_policy = get_policies(fsdp_config, rank)
        my_auto_wrapping_policy = fsdp_auto_wrap_policy(model, LlamaDecoderLayer)

        device_id = 0
        if is_xpu_available():
            device_id = torch.xpu.current_device()
        elif torch.cuda.is_available():
            device_id = torch.cuda.current_device()
        model = FSDP(
            model,
            auto_wrap_policy= my_auto_wrapping_policy if train_config.use_peft else wrapping_policy,
            cpu_offload=CPUOffload(offload_params=True) if fsdp_config.fsdp_cpu_offload else None,
            mixed_precision=mixed_precision_policy if not fsdp_config.pure_bf16 else None,
            sharding_strategy=fsdp_config.sharding_strategy,
            device_mesh=hsdp_device_mesh_plan,
            device_id=device_id,
            limit_all_gathers=True,
            sync_module_states=train_config.low_cpu_fsdp,
            param_init_fn=(lambda module: module.to_empty(device=torch.device("cuda"), recurse=False))
            if train_config.low_cpu_fsdp and rank != 0 else None,
        )
        if fsdp_config.fsdp_activation_checkpointing:            
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable()
            apply_fsdp_checkpointing(model)                      
    elif not train_config.quantization and not train_config.enable_fsdp:
        if is_xpu_available():
            model.to("xpu:0")
        elif torch.cuda.is_available():
            model.to("cuda")

    dataset_config = generate_dataset_config(train_config, kwargs)
    
    # Load and preprocess the dataset for training and validation
    dataset_train_msmt = get_preprocessed_dataset_msmt(
        tokenizer,
        dataset_config,
        curriculum='multi_source_target',
        split="train"
    )
    if not train_config.enable_fsdp or rank == 0:
        print(f"--> Training Set (MP4) Length = {len(dataset_train_msmt)}")

    dataset_train_mmsmt1 = get_preprocessed_dataset_msmt(
        tokenizer,
        dataset_config,
        curriculum='masked_multi_source_target_1lang',
        split="train"
    )
    if not train_config.enable_fsdp or rank == 0:
        print(f"--> Training Set (MP3) Length = {len(dataset_train_mmsmt1)}")
    
    dataset_train_mmsmt2 = get_preprocessed_dataset_msmt(
        tokenizer,
        dataset_config,
        curriculum='masked_multi_source_target_2lang',
        split="train"
    )
    if not train_config.enable_fsdp or rank == 0:
        print(f"--> Training Set (MP2) Length = {len(dataset_train_mmsmt2)}")

    
    dataset_train_mmsmt3 = get_preprocessed_dataset_msmt(
        tokenizer,
        dataset_config,
        curriculum='masked_multi_source_target_3lang',
        split="train"
    )
    if not train_config.enable_fsdp or rank == 0:
        print(f"--> Training Set (MP1) Length = {len(dataset_train_mmsmt3)}")

    

    dataset_val = get_preprocessed_dataset_msmt(
        tokenizer,
        dataset_config,
        curriculum='multi_source_target', # this does NOT matter,
        split="test",
    )
    if not train_config.enable_fsdp or rank == 0:
        print(f"--> Validation Set Length = {len(dataset_val)}")

    if train_config.batching_strategy == "packing":
        dataset_train_msmt = ConcatDataset(dataset_train_msmt, chunk_size=train_config.context_length)
        dataset_train_mmsmt1 = ConcatDataset(dataset_train_mmsmt1, chunk_size=train_config.context_length)
        dataset_train_mmsmt2 = ConcatDataset(dataset_train_mmsmt2, chunk_size=train_config.context_length)
        dataset_train_mmsmt3 = ConcatDataset(dataset_train_mmsmt3, chunk_size=train_config.context_length)


    train_dl_kwargs_msmt = get_dataloader_kwargs(train_config, dataset_train_msmt, tokenizer, "train")
    train_dl_kwargs_mmsmt1 = get_dataloader_kwargs(train_config, dataset_train_mmsmt1, tokenizer, "train")
    train_dl_kwargs_mmsmt2 = get_dataloader_kwargs(train_config, dataset_train_mmsmt2, tokenizer, "train")
    train_dl_kwargs_mmsmt3 = get_dataloader_kwargs(train_config, dataset_train_mmsmt3, tokenizer, "train")

    
    # Create DataLoaders for the training and validation dataset
    train_dataloader_ms = torch.utils.data.DataLoader(
        dataset_train_msmt,
        num_workers=train_config.num_workers_dataloader,
        pin_memory=True,
        #shuffle=bool(dataset_config.shuffle_dataset),
        **train_dl_kwargs_msmt,
    )
    train_dataloader_mms1 = torch.utils.data.DataLoader(
        dataset_train_mmsmt1,
        num_workers=train_config.num_workers_dataloader,
        pin_memory=True,
        #shuffle=dataset_config.shuffle_dataset,
        **train_dl_kwargs_mmsmt1,
    )
    train_dataloader_mms2 = torch.utils.data.DataLoader(
        dataset_train_mmsmt2,
        num_workers=train_config.num_workers_dataloader,
        pin_memory=True,
        #shuffle=dataset_config.shuffle_dataset,
        **train_dl_kwargs_mmsmt2,
    )
    train_dataloader_mms3 = torch.utils.data.DataLoader(
        dataset_train_mmsmt3,
        num_workers=train_config.num_workers_dataloader,
        pin_memory=True,
        #shuffle=dataset_config.shuffle_dataset,
        **train_dl_kwargs_mmsmt3,
    )

    eval_dataloader = None
    if train_config.run_validation:
        if train_config.batching_strategy == "packing":
            dataset_val = ConcatDataset(dataset_val, chunk_size=train_config.context_length)

        val_dl_kwargs = get_dataloader_kwargs(train_config, dataset_val, tokenizer, "val")

        eval_dataloader = torch.utils.data.DataLoader(
            dataset_val,
            num_workers=train_config.num_workers_dataloader,
            pin_memory=True,
            **val_dl_kwargs,
        )
        if len(eval_dataloader) == 0:
            raise ValueError("The eval set size is too small for dataloader to load even one batch. Please increase the size of eval set.")
        else:
            print(f"--> Num of Validation Set Batches loaded = {len(eval_dataloader)}")

    # Initialize the optimizer and learning rate scheduler
    if fsdp_config.pure_bf16 and fsdp_config.optimizer == "anyprecision":
        optimizer = AnyPrecisionAdamW(
            model.parameters(),
            lr=train_config.lr,
            momentum_dtype=torch.bfloat16,
            variance_dtype=torch.bfloat16,
            use_kahan_summation=False,
            weight_decay=train_config.weight_decay,

            #shaomu
            betas=(train_config.adam_beta1, train_config.adam_beta2),
            eps=train_config.adam_eps
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=train_config.lr,
            weight_decay=train_config.weight_decay,

            #shaomu
            betas=(train_config.adam_beta1, train_config.adam_beta2),
            eps=train_config.adam_eps
        )

    # shaomu
    if train_config.use_cosine_schedule_with_warmup:
        if train_config.num_warmup_steps!=0 or train_config.warmup_ratio!= 0.0:
            from transformers import get_cosine_schedule_with_warmup
            
            num_training_steps_msmt = len(dataset_train_msmt) // (world_size*train_config.batch_size_training) / train_config.gradient_accumulation_steps * 1 # 1epoch for this stage
            print(f'num_training_steps_msmt = {num_training_steps_msmt}')
            num_training_steps_mmsmt1 = len(dataset_train_mmsmt1) // (world_size*train_config.batch_size_training) / train_config.gradient_accumulation_steps * 1 # 1epoch for this stage
            print(f'num_training_steps_mmsmt1 = {num_training_steps_mmsmt1}')
            num_training_steps_mmsmt2 = len(dataset_train_mmsmt2) // (world_size*train_config.batch_size_training) / train_config.gradient_accumulation_steps * 1 # 1epoch for this stage
            print(f'num_training_steps_mmsmt2 = {num_training_steps_mmsmt2}')
            num_training_steps_mmsmt3 = len(dataset_train_mmsmt3) // (world_size*train_config.batch_size_training) / train_config.gradient_accumulation_steps * 2 # 1epoch for this stage
            print(f'num_training_steps_mmsmt3 = {num_training_steps_mmsmt3}')
            
            num_training_steps = num_training_steps_msmt+num_training_steps_mmsmt1+num_training_steps_mmsmt2+num_training_steps_mmsmt3
            print('num_training_steps (LR scheduler) = {}'.format(num_training_steps))
            if train_config.warmup_ratio:
                num_warmup_steps = int(num_training_steps * train_config.warmup_ratio)
            else:
                num_warmup_steps = train_config.num_warmup_steps
            print('num_warmup_steps (LR scheduler) = {}'.format(num_warmup_steps))

            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
                )
        else:
            raise ValueError("Error: when enableing use_cosine_schedule_with_warmup, set either num_warmup_steps>0 or warmup_ratio>0.0.")
    else:
        scheduler = StepLR(optimizer, step_size=1, gamma=train_config.gamma)


    # Start the training process
    train_config.num_epochs = 1
    original_output_dir = train_config.output_dir

    train_config.output_dir = original_output_dir+'/Multi-Source'
    os.makedirs(train_config.output_dir, exist_ok=True)
    if not train_config.enable_fsdp or rank == 0:
        print('\nStart curriculum = Multi-Source-Target')
    results = train(
        model,
        train_dataloader_ms,
        eval_dataloader,
        tokenizer,
        optimizer,
        scheduler,
        train_config.gradient_accumulation_steps,
        train_config,
        fsdp_config if train_config.enable_fsdp else None,
        local_rank if train_config.enable_fsdp else None,
        rank if train_config.enable_fsdp else None,
        wandb_run,
    )
    
    if not train_config.enable_fsdp or rank == 0:
        print('\nStart curriculum = Maked Multi-Source-Target 1lang')
    train_config.output_dir = original_output_dir+'/Masked-Multi-Source-Target-1lang'
    os.makedirs(train_config.output_dir, exist_ok=True)
    results = train(
        model,
        train_dataloader_mms1,
        eval_dataloader,
        tokenizer,
        optimizer,
        scheduler,
        train_config.gradient_accumulation_steps,
        train_config,
        fsdp_config if train_config.enable_fsdp else None,
        local_rank if train_config.enable_fsdp else None,
        rank if train_config.enable_fsdp else None,
        wandb_run,
    )
    if not train_config.enable_fsdp or rank == 0:
        print('\nStart curriculum = Maked Multi-Source-Target 2lang')
    train_config.output_dir = original_output_dir+'/Masked-Multi-Source-Target-2lang'
    os.makedirs(train_config.output_dir, exist_ok=True)
    results = train(
        model,
        train_dataloader_mms2,
        eval_dataloader,
        tokenizer,
        optimizer,
        scheduler,
        train_config.gradient_accumulation_steps,
        train_config,
        fsdp_config if train_config.enable_fsdp else None,
        local_rank if train_config.enable_fsdp else None,
        rank if train_config.enable_fsdp else None,
        wandb_run,
    )
    if not train_config.enable_fsdp or rank == 0:
        print('\nStart curriculum = Maked Multi-Source-Target 3lang')
    
    train_config.num_epochs = 2
    if not train_config.enable_fsdp or rank == 0:
        print('\nSet epoch as 2 for Maked Multi-Source-Target 3lang')
    train_config.output_dir = original_output_dir+'/Masked-Multi-Source-Target-3lang'
    os.makedirs(train_config.output_dir, exist_ok=True)
    results = train(
        model,
        train_dataloader_mms3,
        eval_dataloader,
        tokenizer,
        optimizer,
        scheduler,
        train_config.gradient_accumulation_steps,
        train_config,
        fsdp_config if train_config.enable_fsdp else None,
        local_rank if train_config.enable_fsdp else None,
        rank if train_config.enable_fsdp else None,
        wandb_run,
    )
    if not train_config.enable_fsdp or rank==0:
        [print(f'Key: {k}, Value: {v}') for k, v in results.items()]
        if train_config.use_wandb:
            for k,v in results.items():
                wandb_run.summary[k] = v

if __name__ == "__main__":
    fire.Fire(main)
