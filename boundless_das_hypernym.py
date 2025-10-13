#!/usr/bin/env python3
"""
Boundless DAS implementation for hypernym mechanistic interpretability.

This script trains and evaluates Boundless DAS models across different layers and token positions
to understand where and how efficiently the noun→categorical distribution mapping occurs.

Key Features:
- Categorical output handling (full vocabulary distribution)
- 4 key token position analysis
- Multiple layer sweeps
- IIA evaluation with KL divergence
- Model persistence and result visualization
"""

import os
import math
import sys
import argparse
import pickle
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm, trange
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from collections import defaultdict, namedtuple

# Add rankalign to path
sys.path.insert(0, "../rankalign/src")
from utils import get_L_prompt, make_prompt_hypernymy, load_model

# pyvene imports
pyvene_dir = os.getenv('PYVENE', '/datastor1/jdr/pyvene')  # Default fallback
sys.path.append(pyvene_dir)
from pyvene import (
    IntervenableModel,
    BoundlessRotatedSpaceIntervention,
    RepresentationConfig,
    IntervenableConfig,
)
from pyvene import set_seed, count_parameters


def find_token_positions(tokenizer, prompt, noun1, noun2, filter_both=True):
    """
    Find the key token positions in hypernym prompts.
    
    When filter_both=True (single-token nouns):
    - "think": Token before noun
    - "noun": The single noun token  
    - "are": First structural token after noun
    - "a": Second structural token after noun
    
    When filter_both=False (multi-token nouns allowed):
    - "before_noun": Token before first noun token
    - "noun_first": First token of noun
    - "noun_last": Last token of noun
    - "after_noun_1": First structural token after noun ("are")
    - "after_noun_2": Second structural token after noun ("a")
    
    Returns dict with position names and token indices.
    """
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    
    # Find last noun (noun1) in the prompt
    noun1_tokens = tokenizer.encode(f" {noun1.lower()}", add_special_tokens=False)
    if len(noun1_tokens) > 0 and noun1_tokens[0] == tokenizer.encode(" ")[0]:
        noun1_tokens = noun1_tokens[1:]  # Remove space token if present
    
    # Find noun1 position in tokens (search for LAST occurrence)
    noun1_pos = None
    for i in range(len(tokens) - len(noun1_tokens) + 1):
        if tokens[i:i+len(noun1_tokens)] == noun1_tokens:
            noun1_pos = (i, i + len(noun1_tokens) - 1)
            # Don't break - keep searching to find the LAST occurrence
    
    if noun1_pos is None:
        # Try without space
        noun1_tokens = tokenizer.encode(noun1.lower(), add_special_tokens=False)
        for i in range(len(tokens) - len(noun1_tokens) + 1):
            if tokens[i:i+len(noun1_tokens)] == noun1_tokens:
                noun1_pos = (i, i + len(noun1_tokens) - 1)
                # Don't break - keep searching to find the LAST occurrence
    
    if noun1_pos is None:
        raise ValueError(f"Could not find noun '{noun1}' in prompt: {prompt}")
    
    # Define positions based on filtering mode
    if filter_both:
        # Simplified positions for single-token nouns
        positions = {
            'think': max(0, noun1_pos[0] - 1),      # "think"
            'noun': noun1_pos[0],                   # single noun token (noun_first == noun_last)
            'are': min(len(tokens) - 1, noun1_pos[1] + 1),  # "are" 
            'a': min(len(tokens) - 1, noun1_pos[1] + 2),    # "a"
        }
    else:
        # Full positions for multi-token nouns
        positions = {
            'before_noun': max(0, noun1_pos[0] - 1),  # Token before noun (e.g., "think")
            'noun_first': noun1_pos[0],               # First token of noun  
            'noun_last': noun1_pos[1],                # Last token of noun
            'after_noun_1': min(len(tokens) - 1, noun1_pos[1] + 1),  # "are"
            'after_noun_2': min(len(tokens) - 1, noun1_pos[1] + 2),  # "a"
        }
    
    return positions


def filter_dataset(data, tokenizer, variation, filter_both):
    """Apply robust filtering to a dataset."""
    from utils import make_prompt_hypernymy
    
    print(f"Original dataset size: {len(data)}")
    filtered_data = []
    
    for item in data:
        # Check if completion is single token in context
        gen_prompt_obj = make_prompt_hypernymy(item, style="generator", shots="zero", variation=variation)
        
        # Test completion in context: "are a" + completion should be 3 tokens
        test_phrase = "are a" + gen_prompt_obj.completion
        test_tokens = tokenizer.encode(test_phrase, add_special_tokens=False)
        completion_ok = len(test_tokens) == 3
        
        # If filter_both=True, also require single-token noun
        if filter_both:
            # Check if "think" + " " + noun1 produces exactly 2 tokens
            test_phrase = "think " + item.noun1
            test_tokens = tokenizer.encode(test_phrase, add_special_tokens=False)
            noun_ok = len(test_tokens) == 2
        else:
            noun_ok = True  # Don't filter on noun tokens
        
        if completion_ok and noun_ok:
            filtered_data.append(item)
    
    if filter_both:
        print(f"Filtered to single-token completions AND single-token nouns: {len(filtered_data)}")
    else:
        print(f"Filtered to single-token completions only: {len(filtered_data)}")
    
    return filtered_data


def load_hypernym_data(variation="kind-of", seed=0, filter_both=True, train_fraction=0.1):
    """Load hypernym data with proper train/test split and robust filtering."""
    print(f"Loading hypernym data with variation='{variation}', seed={seed}, filter_both={filter_both}")
    
    # Import utilities from rankalign
    sys.path.insert(0, "../rankalign/src")
    from utils import get_L_prompt, load_model
    
    # Load tokenizer for filtering
    _, tokenizer = load_model("google/gemma-2-2b", "cuda")
    
    # Load data using rankalign utilities
    original_cwd = os.getcwd()
    try:
        os.chdir("../rankalign/src")
        L_train, L_test, make_prompt = get_L_prompt(
            task='hypernym',
            split_type='random', 
            seed=seed,
            sample_negative=True,
            variation=variation
        )
    finally:
        os.chdir(original_cwd)
    
    # Apply filtering to both train and test sets
    print("\n=== FILTERING TRAINING DATA ===")
    L_train_filtered = filter_dataset(L_train, tokenizer, variation, filter_both)
    
    print("\n=== FILTERING TEST DATA ===")
    L_test_filtered = filter_dataset(L_test, tokenizer, variation, filter_both)
    
    # Sample training data for faster experimentation
    if train_fraction < 1.0:
        np.random.seed(seed)
        n_train_samples = int(len(L_train_filtered) * train_fraction)
        if n_train_samples > 0:
            indices = np.random.choice(len(L_train_filtered), size=n_train_samples, replace=False)
            L_train_filtered = [L_train_filtered[i] for i in sorted(indices)]
    
    # Shuffle training data for better training dynamics (with reproducible seed)
    np.random.seed(seed + 1)  # Different seed for shuffling
    np.random.shuffle(L_train_filtered)
    
    print(f"\nFinal dataset sizes:")
    print(f"  Training: {len(L_train_filtered)} samples")
    print(f"  Test: {len(L_test_filtered)} samples")
    
    return L_train_filtered, L_test_filtered


def create_das_dataset(data, tokenizer, variation="kind-of", filter_both=True):
    """
    Create dataset for DAS training/evaluation.
    
    For categorical DAS, we need:
    - Base examples: original prompts
    - Source examples: interventions from other examples
    - Labels: full categorical distribution (next-token probabilities)
    """
    samples = []
    
    for item in tqdm(data, desc="Processing samples"):
        # Create generator and discriminator prompts
        gen_prompt_obj = make_prompt_hypernymy(item, style="generator", shots="zero", variation=variation)
        disc_prompt_obj = make_prompt_hypernymy(item, style="discriminator", shots="zero", variation=variation)
        
        gen_prompt = gen_prompt_obj.prompt
        disc_prompt = disc_prompt_obj.prompt
        gen_completion = gen_prompt_obj.completion
        
        # Note: Filtering is now done in load_hypernym_data
        
        # Tokenize prompts
        gen_tokens = tokenizer.encode(gen_prompt, add_special_tokens=True)
        disc_tokens = tokenizer.encode(disc_prompt, add_special_tokens=True)
        
        # Find token positions
        try:
            positions = find_token_positions(tokenizer, gen_prompt, item.noun1, item.noun2, filter_both)
        except ValueError as e:
            print(f"Skipping item due to position error: {e}")
            continue
        
        # Create sample
        sample = {
            'item': item,
            'gen_prompt': gen_prompt,
            'disc_prompt': disc_prompt,
            'gen_completion': gen_completion,
            'gen_tokens': gen_tokens,
            'disc_tokens': disc_tokens,
            'positions': positions,
            'taxonomic': item.taxonomic,
            'similarity': item.sim,
        }
        samples.append(sample)
    
    print(f"Created {len(samples)} processed samples")
    return samples


def create_intervention_pairs(samples, seed=42):
    """Create source-base pairs for intervention."""
    np.random.seed(seed)
    
    # For each sample, randomly pair it with another sample as intervention source
    n_samples = len(samples)
    source_indices = np.random.permutation(n_samples)
    
    pairs = []
    Pair = namedtuple('Pair', ['base', 'source'])
    
    for i, source_idx in enumerate(source_indices):
        pairs.append(Pair(samples[i], samples[source_idx]))
    
    return pairs


def create_das_dataloader(pairs, position_name, batch_size=8, max_length=512):
    """Create DataLoader for DAS training/evaluation."""
    
    # Extract data for the specific position
    input_ids = []
    source_input_ids = []
    attention_masks = []
    source_attention_masks = []
    base_positions = []
    source_positions = []
    labels = []  # For categorical DAS, these will be next-token distributions
    
    for pair in pairs:
        base_tokens = pair.base['gen_tokens']
        source_tokens = pair.source['gen_tokens']
        
        # Pad/truncate to max_length
        base_tokens = base_tokens[:max_length]
        source_tokens = source_tokens[:max_length]
        
        base_pos = pair.base['positions'][position_name]
        source_pos = pair.source['positions'][position_name]
        
        # Ensure positions are within bounds
        base_pos = min(base_pos, len(base_tokens) - 1)
        source_pos = min(source_pos, len(source_tokens) - 1)
        
        input_ids.append(base_tokens)
        source_input_ids.append(source_tokens)
        base_positions.append(base_pos)
        source_positions.append(source_pos)
        
        # Create attention masks
        base_mask = [1] * len(base_tokens)
        source_mask = [1] * len(source_tokens)
        attention_masks.append(base_mask)
        source_attention_masks.append(source_mask)
        
        # For categorical DAS, we'll compute the label distribution during training
        # For now, create a placeholder
        labels.append([-100] * len(base_tokens))  # Will be replaced with distributions
    
    # Pad sequences
    max_len = max(len(seq) for seq in input_ids)
    max_len = min(max_len, max_length)
    
    def pad_sequence(seq, max_len, pad_value=0):
        return seq + [pad_value] * (max_len - len(seq))
    
    input_ids = [pad_sequence(seq, max_len) for seq in input_ids]
    source_input_ids = [pad_sequence(seq, max_len) for seq in source_input_ids]
    attention_masks = [pad_sequence(mask, max_len, 0) for mask in attention_masks]
    source_attention_masks = [pad_sequence(mask, max_len, 0) for mask in source_attention_masks]
    labels = [pad_sequence(label, max_len, -100) for label in labels]
    
    # Adjust positions for padding
    # (positions should remain the same since we pad at the end)
    
    dataset = Dataset.from_dict({
        'input_ids': input_ids,
        'source_input_ids': source_input_ids,
        'attention_mask': attention_masks,
        'source_attention_mask': source_attention_masks,
        'base_positions': base_positions,
        'source_positions': source_positions,
        'labels': labels,
    }).with_format("torch")
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader


def simple_boundless_das_config(model, layer):
    """Create Boundless DAS configuration."""
    config = IntervenableConfig(
        model_type=type(model),
        representations=[
            RepresentationConfig(
                layer,              # layer
                "block_output",     # intervention type
            ),
        ],
        intervention_types=BoundlessRotatedSpaceIntervention,
    )
    return config


def compute_categorical_loss(logits, target_logits, intervenable, kl_weight=1.0, boundary_weight=1.0):
    """
    Compute loss for categorical DAS.
    
    Args:
        logits: Intervention logits [batch, seq_len, vocab_size]
        target_logits: Target distribution logits to match (e.g., clean SOURCE forward pass) [batch, seq_len, vocab_size]
        intervenable: IntervenableModel instance
        kl_weight: Weight for KL divergence loss
        boundary_weight: Weight for boundary sparsity loss
    """
    # Use the last token position for next-token prediction
    intervention_probs = F.softmax(logits[:, -1, :], dim=-1)
    target_probs = F.softmax(target_logits[:, -1, :], dim=-1)
    
    # KL divergence: KL(intervention || target)
    # This trains the intervention to match the TARGET (e.g., source) distribution
    kl_loss = F.kl_div(
        F.log_softmax(logits[:, -1, :], dim=-1),
        target_probs,
        reduction='batchmean'
    )
    
    # Boundary sparsity loss
    boundary_loss = 0.0
    for k, v in intervenable.interventions.items():
        boundary_loss += v[0].intervention_boundaries.sum()
    
    total_loss = kl_weight * kl_loss + boundary_weight * boundary_loss
    
    return total_loss, kl_loss.item(), boundary_loss.item()


def train_boundless_das(model, tokenizer, train_dataloader, layer, position_name, 
                       epochs=2, device="cuda", save_path=None, test_dataloader=None, log_file=None):
    """Train Boundless DAS model."""
    
    print(f"Training Boundless DAS for layer {layer}, position {position_name}")
    
    # Setup logging
    import csv
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        with open(log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'step', 'train_loss', 'train_kl', 'train_boundary', 'test_iia'])
    
    # Create intervenable model
    config = simple_boundless_das_config(model, layer)
    intervenable = IntervenableModel(config, model)
    intervenable.set_device(device)
    intervenable.disable_model_gradients()
    
    # Setup optimizer
    t_total = len(train_dataloader) * epochs
    warm_up_steps = int(0.1 * t_total)
    
    optimizer_params = []
    for k, v in intervenable.interventions.items():
        optimizer_params += [{"params": v[0].rotate_layer.parameters()}]
        optimizer_params += [{"params": v[0].intervention_boundaries, "lr": 1e-2}]
    
    optimizer = torch.optim.Adam(optimizer_params, lr=1e-3)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warm_up_steps, num_training_steps=t_total
    )
    
    # Temperature schedule for sparsity
    temperature_start = 50.0
    temperature_end = 0.1
    target_total_step = len(train_dataloader) * epochs
    temperature_schedule = torch.linspace(
        temperature_start, temperature_end, target_total_step
    ).to(torch.bfloat16).to(device)
    
    # Training loop
    intervenable.model.train()
    total_step = 0
    gradient_accumulation_steps = 4
    
    print(f"Model trainable parameters: {count_parameters(intervenable.model)}")
    print(f"Intervention trainable parameters: {intervenable.count_parameters()}")
    
    for epoch in range(epochs):
        epoch_iterator = tqdm(train_dataloader, desc=f"Epoch {epoch}")
        
        for step, batch in enumerate(epoch_iterator):
            # Move to device
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            
            intervenable.set_temperature(temperature_schedule[total_step])
            
            # Get SOURCE forward pass for target distribution matching
            with torch.no_grad():
                source_outputs_for_target = model(
                    input_ids=batch['source_input_ids'],
                    attention_mask=batch['source_attention_mask']
                )
            
            # Intervention forward pass
            _, counterfactual_outputs = intervenable(
                {"input_ids": batch['input_ids'], "attention_mask": batch['attention_mask']},
                [{"input_ids": batch['source_input_ids'], "attention_mask": batch['source_attention_mask']}],
                {"sources->base": ([[[pos] for pos in batch['source_positions'].tolist()]], 
                                  [[[pos] for pos in batch['base_positions'].tolist()]])}
            )
            
            # Compute loss (match intervention to SOURCE distribution)
            loss, kl_loss, boundary_loss = compute_categorical_loss(
                counterfactual_outputs.logits, source_outputs_for_target.logits, intervenable
            )
            
            # Backprop
            if gradient_accumulation_steps > 1:
                loss = loss / gradient_accumulation_steps
            
            loss.backward()
            
            if total_step % gradient_accumulation_steps == 0:
                if not (gradient_accumulation_steps > 1 and total_step == 0):
                    optimizer.step()
                    scheduler.step()
                    intervenable.set_zero_grad()
            
            # Update progress
            epoch_iterator.set_postfix({
                'loss': f'{loss.item():.3f}',
                'kl': f'{kl_loss:.3f}',
                'boundary': f'{boundary_loss:.3f}'
            })
            
            # Log training loss to file (every 10 steps to avoid too much I/O)
            if log_file and total_step % 10 == 0:
                with open(log_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([epoch, step, loss.item(), kl_loss, boundary_loss, ''])
            
            total_step += 1
        
        # Evaluate on test set at end of each epoch
        if test_dataloader is not None:
            print(f"\nEvaluating on test set after epoch {epoch}...")
            test_iia = evaluate_das_iia(intervenable, test_dataloader, device)
            print(f"Epoch {epoch} Test IIA: {test_iia['iia_score']:.4f}")
            
            # Log test results to file
            if log_file:
                with open(log_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([epoch, 'END_EPOCH', '', '', '', test_iia['iia_score']])
    
    # Save model if path provided
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        intervenable.save(save_path)
        print(f"Saved model to {save_path}")
    
    return intervenable


def evaluate_das_iia(intervenable, test_dataloader, device="cuda"):
    """
    Evaluate multiple metrics comparing intervened vs source distributions.
    KL and JS are computed in log base 2 (i.e., measured in bits).
    """
    intervenable.model.eval()

    # Aggregates
    total_fwd_kl_bits = 0.0
    total_js_bits = 0.0
    total_samples = 0

    # Accuracy@k
    k_list = [1, 10, 100, 1000]
    acc_hits = {k: 0 for k in k_list}

    # MRR
    total_mrr = 0.0

    # Flip-to-source
    flip_numer = 0
    flip_eligible = 0

    # Jaccard top-k overlap
    jacc_k_list = [10, 100, 1000]
    total_jacc = {k: 0.0 for k in jacc_k_list}

    ln2 = math.log(2.0)

    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="Evaluating (multi-metric)"):
            # Move to device
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            # SOURCE forward pass (target distribution)
            source_outputs = intervenable.model(
                input_ids=batch['source_input_ids'],
                attention_mask=batch['source_attention_mask']
            )
            source_logits = source_outputs.logits[:, -1, :]
            source_probs = F.softmax(source_logits, dim=-1)

            # BASE forward pass (for flip eligibility)
            base_outputs = intervenable.model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask']
            )
            base_logits = base_outputs.logits[:, -1, :]

            # Intervention forward pass
            _, counterfactual_outputs = intervenable(
                {"input_ids": batch['input_ids'], "attention_mask": batch['attention_mask']},
                [{"input_ids": batch['source_input_ids'], "attention_mask": batch['source_attention_mask']}],
                {"sources->base": (
                    [[[pos] for pos in batch['source_positions'].tolist()]],
                    [[[pos] for pos in batch['base_positions'].tolist()]]
                )}
            )
            int_logits = counterfactual_outputs.logits[:, -1, :]
            int_probs = F.softmax(int_logits, dim=-1)

            bsz, vocab_size = int_probs.shape

            # Forward KL (nats) -> bits
            fwd_kl_nats = F.kl_div(F.log_softmax(int_logits, dim=-1), source_probs, reduction='batchmean')
            fwd_kl_bits = fwd_kl_nats.item() / ln2
            total_fwd_kl_bits += fwd_kl_bits * bsz

            # JS divergence (bits): 0.5*(KL(P||M)+KL(Q||M)) with M=0.5(P+Q)
            M = 0.5 * (int_probs + source_probs)
            js_nats = 0.5 * (
                F.kl_div(F.log_softmax(int_logits, dim=-1), M, reduction='batchmean') +
                F.kl_div(torch.log(M + 1e-12), source_probs, reduction='batchmean')
            )
            js_bits = js_nats.item() / ln2
            total_js_bits += js_bits * bsz

            # Acc@k and MRR based on source argmax token
            src_argmax = torch.argmax(source_logits, dim=-1)  # [bsz]
            int_sorted = torch.argsort(int_logits, dim=-1, descending=True)  # [bsz, vocab]
            for k in k_list:
                k_eff = min(k, vocab_size)
                topk = int_sorted[:, :k_eff]
                hits = (topk == src_argmax.unsqueeze(1)).any(dim=1).float().sum().item()
                acc_hits[k] += hits

            # MRR
            # Find rank of src_argmax in intervened ordering
            # ranks: index in sorted +1
            # build inverse ranks efficiently
            inv_rank = torch.empty(bsz, dtype=torch.long, device=int_logits.device)
            # Scatter ranks
            ranks = torch.empty_like(int_sorted)
            ranks.scatter_(1, int_sorted, torch.arange(1, vocab_size + 1, device=int_logits.device).unsqueeze(0).expand_as(int_sorted))
            inv_rank = ranks.gather(1, src_argmax.unsqueeze(1)).squeeze(1)
            total_mrr += (1.0 / inv_rank.float()).sum().item()

            # Flip-to-source
            base_argmax = torch.argmax(base_logits, dim=-1)
            int_argmax = torch.argmax(int_logits, dim=-1)
            eligible = (base_argmax != src_argmax)
            flip_eligible += eligible.sum().item()
            flip_numer += ((eligible) & (int_argmax == src_argmax)).sum().item()

            # Jaccard overlaps
            for kk in jacc_k_list:
                k_eff = min(kk, vocab_size)
                topk_int = int_sorted[:, :k_eff]
                topk_src = torch.argsort(source_logits, dim=-1, descending=True)[:, :k_eff]
                # compute Jaccard per row
                # convert to sets via boolean masks
                mask_int = torch.zeros(bsz, vocab_size, dtype=torch.bool, device=int_logits.device)
                mask_src = torch.zeros_like(mask_int)
                mask_int.scatter_(1, topk_int, True)
                mask_src.scatter_(1, topk_src, True)
                inter = (mask_int & mask_src).sum(dim=1).float()
                union = (mask_int | mask_src).sum(dim=1).float().clamp_min(1.0)
                jacc = (inter / union).sum().item()
                total_jacc[kk] += jacc

            total_samples += bsz

    # Averages
    mean_fwd_kl_bits = total_fwd_kl_bits / max(1, total_samples)
    fwd_kl_iia = 1.0 / (1.0 + mean_fwd_kl_bits)
    js_bits_mean = total_js_bits / max(1, total_samples)
    js_similarity = 1.0 - js_bits_mean

    acc_at_k = {k: acc_hits[k] / max(1, total_samples) for k in k_list}
    mrr_src = total_mrr / max(1, total_samples)
    flip_frac = (flip_numer / flip_eligible) if flip_eligible > 0 else 0.0

    jacc_avg = {kk: total_jacc[kk] / max(1, total_samples) for kk in jacc_k_list}

    # Also get boundary sparsity and effective dims
    boundary_sparsity = 0.0
    for k, v in intervenable.interventions.items():
        boundary_sparsity += v[0].intervention_boundaries.sum().item()
    first_intervention_key = list(intervenable.interventions.keys())[0]
    first_intervention = intervenable.interventions[first_intervention_key][0]

    return {
        'iia_score': fwd_kl_iia,
        'mean_kl_bits': mean_fwd_kl_bits,
        'js_bits_mean': js_bits_mean,
        'js_similarity': js_similarity,
        'acc@1': acc_at_k.get(1, 0.0),
        'acc@10': acc_at_k.get(10, 0.0),
        'acc@100': acc_at_k.get(100, 0.0),
        'acc@1000': acc_at_k.get(1000, 0.0),
        'mrr_src': mrr_src,
        'flip_to_source': flip_frac,
        'flip_eligible_count': flip_eligible,
        'jacc_top10': jacc_avg.get(10, 0.0),
        'jacc_top100': jacc_avg.get(100, 0.0),
        'jacc_top1000': jacc_avg.get(1000, 0.0),
        'boundary_sparsity': boundary_sparsity,
        'effective_dims': (first_intervention.intervention_boundaries > 0.5).sum().item()
    }


def run_consistency_checks(data, tokenizer, variation="kind-of"):
    """
    Run comprehensive consistency checks for filter_both=True mode.
    Verifies that all examples have identical prompt structure and positions.
    """
    print(f"\n{'='*60}")
    print("CONSISTENCY CHECKS")
    print(f"{'='*60}")
    
    from utils import make_prompt_hypernymy
    from collections import Counter
    
    prompt_lengths = []
    position_tokens = {
        'think': [],
        'noun': [],
        'are': [],
        'a': []
    }
    position_indices = {
        'think': [],
        'noun': [],
        'are': [],
        'a': []
    }
    
    print(f"Checking consistency across all {len(data)} examples...")
    
    for i, item in enumerate(data):
        # Generate prompt
        gen_prompt_obj = make_prompt_hypernymy(item, style="generator", shots="zero", variation=variation)
        prompt = gen_prompt_obj.prompt
        
        # Tokenize
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        prompt_lengths.append(len(tokens))
        
        # Get positions
        try:
            positions = find_token_positions(tokenizer, prompt, item.noun1, item.noun2, filter_both=True)
            
            # Store position indices
            for pos_name, pos_idx in positions.items():
                position_indices[pos_name].append(pos_idx)
                # Store actual token at that position
                token = tokenizer.decode([tokens[pos_idx]])
                position_tokens[pos_name].append(token)
                
        except Exception as e:
            print(f"❌ Error processing example {i}: {e}")
            continue
    
    # Check prompt length consistency
    unique_lengths = set(prompt_lengths)
    print(f"\nPrompt Length Consistency:")
    print(f"  Unique prompt lengths: {sorted(unique_lengths)}")
    if len(unique_lengths) == 1:
        print(f"  ✅ Perfect consistency: All prompts have {list(unique_lengths)[0]} tokens")
    else:
        print(f"  ❌ Length variation detected!")
        length_counts = Counter(prompt_lengths)
        for length, count in sorted(length_counts.items()):
            print(f"    {length} tokens: {count} examples ({count/len(prompt_lengths)*100:.1f}%)")
    
    # Check position consistency
    print(f"\nPosition Consistency:")
    all_consistent = True
    
    for pos_name in ['think', 'noun', 'are', 'a']:
        indices = position_indices[pos_name]
        tokens = position_tokens[pos_name]
        
        unique_indices = set(indices)
        unique_tokens = set(tokens)
        
        print(f"  {pos_name.upper()}:")
        print(f"    Position indices: {sorted(unique_indices)}")
        
        if len(unique_indices) == 1:
            print(f"    ✅ Perfect position consistency: always at position {list(unique_indices)[0]}")
        else:
            print(f"    ❌ Position variation detected!")
            all_consistent = False
            pos_counts = Counter(indices)
            for pos, count in sorted(pos_counts.items()):
                print(f"      Position {pos}: {count} examples ({count/len(indices)*100:.1f}%)")
        
        # For structural tokens, check token consistency
        if pos_name in ['think', 'are', 'a']:
            if len(unique_tokens) == 1:
                print(f"    ✅ Perfect token consistency: always '{list(unique_tokens)[0]}'")
            else:
                print(f"    ❌ Token variation detected: {unique_tokens}")
                all_consistent = False
        else:  # For 'noun', expect variation
            print(f"    📊 {len(unique_tokens)} unique nouns (expected variation)")
    
    # Final summary
    print(f"\n{'='*60}")
    if len(unique_lengths) == 1 and all_consistent:
        print("✅ PERFECT CONSISTENCY: Ready for Boundless DAS!")
        print(f"✅ All {len(data)} examples have identical structure")
        print(f"✅ Positions: think={list(set(position_indices['think']))[0]}, noun={list(set(position_indices['noun']))[0]}, are={list(set(position_indices['are']))[0]}, a={list(set(position_indices['a']))[0]}")
    else:
        print("❌ CONSISTENCY ISSUES DETECTED!")
        print("❌ Dataset may not be suitable for reliable Boundless DAS")
        raise ValueError("Dataset failed consistency checks - aborting analysis")
    print(f"{'='*60}\n")


def run_layer_position_sweep(model_name, device="cuda:2", train_fraction=0.1, epochs=2, filter_both=True):
    """Run comprehensive sweep across layers and positions."""
    
    # Configuration
    layers = [-1, -6, -11, -16, -21, -26]  # Last layer, last-5, etc.
    variation = "kind-of"
    seed = 0
    
    # Define positions based on filtering mode
    if filter_both:
        positions = ['think', 'noun', 'are', 'a']  # Single-token noun positions
    else:
        positions = ['before_noun', 'noun_first', 'noun_last', 'after_noun_1', 'after_noun_2']  # Multi-token noun positions
    
    # Load model and tokenizer
    print(f"Loading model: {model_name}")
    model, tokenizer = load_model(model_name, device)
    model = model.to(device)
    
    # Convert negative layer indices to positive
    num_layers = len(model.transformer.h) if hasattr(model, 'transformer') else len(model.model.layers)
    actual_layers = [num_layers + layer if layer < 0 else layer for layer in layers]
    
    print(f"Model has {num_layers} layers")
    print(f"Testing layers: {actual_layers}")
    print(f"Positions: {positions}")
    
    # Load data with proper train/test split
    train_data, test_data = load_hypernym_data(variation=variation, seed=seed, filter_both=filter_both, train_fraction=train_fraction)
    
    # Run consistency checks on test data if filter_both=True
    if filter_both:
        run_consistency_checks(test_data, tokenizer, variation)
    
    # Create DAS datasets
    train_samples = create_das_dataset(train_data, tokenizer, variation=variation, filter_both=filter_both)
    test_samples = create_das_dataset(test_data, tokenizer, variation=variation, filter_both=filter_both)
    
    print(f"Train samples: {len(train_samples)}, Test samples: {len(test_samples)}")
    
    # Create intervention pairs
    train_pairs = create_intervention_pairs(train_samples)
    test_pairs = create_intervention_pairs(test_samples)
    
    # Results storage
    # Initialize metric matrices
    results = np.zeros((len(actual_layers), len(positions)))  # forward-KL IIA
    boundary_results = np.zeros((len(actual_layers), len(positions)))
    js_results = np.zeros_like(results)
    acc1_results = np.zeros_like(results)
    acc10_results = np.zeros_like(results)
    acc100_results = np.zeros_like(results)
    acc1000_results = np.zeros_like(results)
    mrr_results = np.zeros_like(results)
    flip_results = np.zeros_like(results)
    flip_eligible_counts = np.zeros_like(results)
    jacc10_results = np.zeros_like(results)
    jacc100_results = np.zeros_like(results)
    jacc1000_results = np.zeros_like(results)
    
    # Main sweep
    for i, layer in enumerate(actual_layers):
        for j, position in enumerate(positions):
            print(f"\n{'='*50}")
            print(f"Training: Layer {layer}, Position {position}")
            print(f"{'='*50}")
            
            try:
                # Create dataloaders
                train_dataloader = create_das_dataloader(train_pairs, position, batch_size=4)
                test_dataloader = create_das_dataloader(test_pairs, position, batch_size=4)
                
                # Define save path and log file
                save_path = f"models/boundless_das/{model_name.replace('/', '_')}/layer_{layer}_pos_{position}"
                log_path = f"logs/boundless_das/{model_name.replace('/', '_')}/layer_{layer}_pos_{position}.csv"
                
                # Train model
                intervenable = train_boundless_das(
                    model, tokenizer, train_dataloader, layer, position,
                    epochs=epochs, device=device, save_path=save_path,
                    test_dataloader=test_dataloader, log_file=log_path
                )
                
                # Evaluate
                eval_results = evaluate_das_iia(intervenable, test_dataloader, device=device)
                
                # Store results
                results[i, j] = eval_results['iia_score']
                boundary_results[i, j] = eval_results['boundary_sparsity']
                js_results[i, j] = eval_results['js_similarity']
                acc1_results[i, j] = eval_results['acc@1']
                acc10_results[i, j] = eval_results['acc@10']
                acc100_results[i, j] = eval_results['acc@100']
                acc1000_results[i, j] = eval_results['acc@1000']
                mrr_results[i, j] = eval_results['mrr_src']
                flip_results[i, j] = eval_results['flip_to_source']
                flip_eligible_counts[i, j] = eval_results['flip_eligible_count']
                jacc10_results[i, j] = eval_results['jacc_top10']
                jacc100_results[i, j] = eval_results['jacc_top100']
                jacc1000_results[i, j] = eval_results['jacc_top1000']
                
                print(f"IIA Score: {eval_results['iia_score']:.4f}")
                print(f"Forward KL (bits): {eval_results['mean_kl_bits']:.4f}")
                print(f"JS similarity: {eval_results['js_similarity']:.4f}")
                print(f"Boundary Sparsity: {eval_results['boundary_sparsity']:.2f}")
                print(f"Effective Dimensions: {eval_results['effective_dims']}")
                
                # Save intermediate results
                tag = model_name.replace('/', '_')
                np.save(f"results_iia_{tag}.npy", results)
                np.save(f"results_js_{tag}.npy", js_results)
                np.save(f"results_acc1_{tag}.npy", acc1_results)
                np.save(f"results_acc10_{tag}.npy", acc10_results)
                np.save(f"results_acc100_{tag}.npy", acc100_results)
                np.save(f"results_acc1000_{tag}.npy", acc1000_results)
                np.save(f"results_mrr_{tag}.npy", mrr_results)
                np.save(f"results_flip_{tag}.npy", flip_results)
                np.save(f"results_flip_eligible_{tag}.npy", flip_eligible_counts)
                np.save(f"results_jacc10_{tag}.npy", jacc10_results)
                np.save(f"results_jacc100_{tag}.npy", jacc100_results)
                np.save(f"results_jacc1000_{tag}.npy", jacc1000_results)
                np.save(f"results_boundary_{tag}.npy", boundary_results)
                
            except Exception as e:
                import traceback
                print(f"Error training layer {layer}, position {position}:")
                print(f"Exception type: {type(e).__name__}")
                print(f"Exception message: {str(e)}")
                print("Full traceback:")
                traceback.print_exc()
                results[i, j] = 0.0
                boundary_results[i, j] = 0.0
    
    return (
        results,
        boundary_results,
        actual_layers,
        positions,
        {
            'js': js_results,
            'acc1': acc1_results,
            'acc10': acc10_results,
            'acc100': acc100_results,
            'acc1000': acc1000_results,
            'mrr': mrr_results,
            'flip': flip_results,
            'flip_eligible': flip_eligible_counts,
            'jacc10': jacc10_results,
            'jacc100': jacc100_results,
            'jacc1000': jacc1000_results,
        }
    )


def plot_heatmap(results, layers, positions, title="Boundless DAS IIA Scores", save_path="das_heatmap.png"):
    """Create heatmap visualization of results."""
    plt.figure(figsize=(10, 6))
    
    # Create labels
    layer_labels = [str(layer) for layer in layers]
    pos_labels = [pos.replace('_', ' ').title() for pos in positions]
    
    sns.heatmap(
        results, 
        annot=True, 
        fmt=".3f", 
        cmap="viridis",
        xticklabels=pos_labels,
        yticklabels=layer_labels,
        cbar_kws={'label': 'IIA Score'}
    )
    
    plt.title(title)
    plt.ylabel("Model Layer")
    plt.xlabel("Token Position")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Heatmap saved to {save_path}")


def plot_multi_panel(mats, layers, positions, subtitles, title, save_path):
    """Plot multiple heatmaps (same axes) in one figure (row of subplots)."""
    n = len(mats)
    plt.figure(figsize=(5*n, 6))
    layer_labels = [str(layer) for layer in layers]
    pos_labels = [pos.replace('_', ' ').title() for pos in positions]
    vmin = min(float(np.min(m)) for m in mats)
    vmax = max(float(np.max(m)) for m in mats)
    for idx, m in enumerate(mats):
        ax = plt.subplot(1, n, idx+1)
        sns.heatmap(
            m,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            xticklabels=pos_labels,
            yticklabels=layer_labels,
            vmin=vmin,
            vmax=vmax,
            cbar=(idx==n-1),
            annot_kws={"size": 6},
            linewidths=0.3,
            linecolor="white"
        )
        ax.set_title(subtitles[idx])
        if idx == 0:
            ax.set_ylabel("Model Layer")
        else:
            ax.set_ylabel("")
        ax.set_xlabel("Token Position")
    plt.suptitle(title)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Multi-panel heatmap saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Boundless DAS for Hypernym Mechanistic Interpretability")
    parser.add_argument("--model", type=str, default="google/gemma-2-2b", 
                       help="Model name or path")
    parser.add_argument("--device", type=str, default="cuda:2", 
                       help="Device to use")
    parser.add_argument("--train_fraction", type=float, default=0.1, 
                       help="Fraction of training data to use")
    parser.add_argument("--epochs", type=int, default=2, 
                       help="Training epochs")
    parser.add_argument("--filter_both", action="store_true", default=True,
                       help="Filter for both single-token completions and single-token nouns")
    parser.add_argument("--output_dir", type=str, default="boundless_das_results", 
                       help="Output directory for results")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run sweep
    results, boundary_results, layers, positions, extras = run_layer_position_sweep(
        args.model, args.device, args.train_fraction, args.epochs, args.filter_both
    )
    
    # Save results
    results_path = os.path.join(args.output_dir, f"iia_results_{args.model.replace('/', '_')}.npy")
    boundary_path = os.path.join(args.output_dir, f"boundary_results_{args.model.replace('/', '_')}.npy")
    
    np.save(results_path, results)
    np.save(boundary_path, boundary_results)
    
    # Create visualizations
    plot_heatmap(
        results, layers, positions,
        title=f"Boundless DAS IIA Scores - {args.model}",
        save_path=os.path.join(args.output_dir, f"iia_heatmap_{args.model.replace('/', '_')}.png")
    )
    
    plot_heatmap(
        boundary_results, layers, positions,
        title=f"Boundary Sparsity - {args.model}",
        save_path=os.path.join(args.output_dir, f"boundary_heatmap_{args.model.replace('/', '_')}.png")
    )

    # Additional single-metric heatmaps
    plot_heatmap(
        extras['js'], layers, positions,
        title=f"JS Similarity (1-JS) - {args.model}",
        save_path=os.path.join(args.output_dir, f"js_heatmap_{args.model.replace('/', '_')}.png")
    )
    plot_heatmap(
        extras['mrr'], layers, positions,
        title=f"MRR (source argmax) - {args.model}",
        save_path=os.path.join(args.output_dir, f"mrr_heatmap_{args.model.replace('/', '_')}.png")
    )
    plot_heatmap(
        extras['flip'], layers, positions,
        title=f"Flip-to-Source Fraction - {args.model}",
        save_path=os.path.join(args.output_dir, f"flip_heatmap_{args.model.replace('/', '_')}.png")
    )
    plot_heatmap(
        extras['flip_eligible'], layers, positions,
        title=f"Flip-Eligible Count - {args.model}",
        save_path=os.path.join(args.output_dir, f"flip_eligible_heatmap_{args.model.replace('/', '_')}.png")
    )

    # Multi-panel: Acc@k
    plot_multi_panel(
        [extras['acc1'], extras['acc10'], extras['acc100'], extras['acc1000']],
        layers, positions,
        ["Acc@1", "Acc@10", "Acc@100", "Acc@1000"],
        title=f"Accuracy@k - {args.model}",
        save_path=os.path.join(args.output_dir, f"acc_multi_{args.model.replace('/', '_')}.png")
    )

    # Multi-panel: Jaccard top-k overlap
    plot_multi_panel(
        [extras['jacc10'], extras['jacc100'], extras['jacc1000']],
        layers, positions,
        ["Top-10 Jaccard", "Top-100 Jaccard", "Top-1000 Jaccard"],
        title=f"Top-k Overlap (Jaccard) - {args.model}",
        save_path=os.path.join(args.output_dir, f"jacc_multi_{args.model.replace('/', '_')}.png")
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print("BOUNDLESS DAS RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Model: {args.model}")
    print(f"Best IIA Score: {np.max(results):.4f}")
    best_idx = np.unravel_index(np.argmax(results), results.shape)
    print(f"Best Layer: {layers[best_idx[0]]}")
    print(f"Best Position: {positions[best_idx[1]]}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()