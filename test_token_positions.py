#!/usr/bin/env python3
"""
Quick test to analyze the tokens that appear after the last noun in hypernym prompts.
This will help us understand the consistent structural patterns.
"""

import sys
import os
import numpy as np
from collections import Counter

# Add rankalign to path
sys.path.insert(0, "../rankalign/src")
from utils import get_L_prompt, make_prompt_hypernymy, load_model

def analyze_post_noun_tokens(variation="kind-of", seed=0, n_samples=100, filter_both=True):
    """Analyze what tokens consistently appear after the last noun."""
    
    if n_samples is None:
        print(f"Analyzing post-noun tokens for variation='{variation}', analyzing ALL examples, filter_both={filter_both}")
    else:
        print(f"Analyzing post-noun tokens for variation='{variation}', n_samples={n_samples}, filter_both={filter_both}")
    
    # Load model and tokenizer
    model, tokenizer = load_model("google/gemma-2-2b", "cuda")
    
    # Load data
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
        # Use test set for analysis
        LL = L_test
    finally:
        os.chdir(original_cwd)
    
    # Debug the structure of LL
    print(f"LL type: {type(LL)}")
    print(f"LL length: {len(LL) if hasattr(LL, '__len__') else 'no length'}")
    if hasattr(LL, '__len__') and len(LL) > 0:
        print(f"First element type: {type(LL[0])}")
        print(f"First element: {LL[0]}")
    
    # Always filter for single-token completions
    print(f"Original dataset size: {len(LL)}")
    filtered_LL = []
    for item in LL:
        # Check if completion is single token in context
        gen_prompt_obj = make_prompt(item, style="generator", shots="zero")
        
        # Test completion in context: "are a" + completion should be 3 tokens
        # This catches edge cases where completion tokenizes differently in isolation vs context
        test_phrase = "are a" + gen_prompt_obj.completion
        print(test_phrase)
        test_tokens = tokenizer.encode(test_phrase, add_special_tokens=False)
        completion_ok = len(test_tokens) == 3
        
        # If filter_both=True, also require single-token noun
        if filter_both:
            # Check if "think" + " " + noun1 produces exactly 2 tokens
            # This catches cases where the noun itself is one token regardless of leading space
            test_phrase = "think " + item.noun1
            test_tokens = tokenizer.encode(test_phrase, add_special_tokens=False)
            noun_ok = len(test_tokens) == 2
        else:
            noun_ok = True  # Don't filter on noun tokens
        
        if completion_ok and noun_ok:
            filtered_LL.append(item)
    
    LL = filtered_LL
    if filter_both:
        print(f"Filtered to single-token completions AND single-token nouns: {len(LL)}")
    else:
        print(f"Filtered to single-token completions only: {len(LL)}")
    
    # Take subset for analysis (if n_samples specified)
    if n_samples is not None:
        LL = LL[:n_samples]
    
    post_noun_sequences = []
    token_positions = []
    
    # Track absolute positions for each key position type
    absolute_positions = {
        'before_noun': [],
        'noun_first': [],
        'noun_last': [],
        'after_noun_1': [],
        'after_noun_2': []
    }
    
    # Track actual tokens at each position type
    position_tokens = {
        'before_noun': [],
        'noun_first': [],
        'noun_last': [],
        'after_noun_1': [],
        'after_noun_2': []
    }
    
    for i, item in enumerate(LL):
        # Debug first item
        if i == 0:
            print(f"Item type: {type(item)}")
            print(f"Item contents: {item}")
            if hasattr(item, 'noun1'):
                print(f"Has noun1: {item.noun1}")
            elif isinstance(item, (list, tuple)):
                print(f"Is sequence with length: {len(item)}")
                print(f"First element: {item[0] if len(item) > 0 else 'empty'}")
        
        # Create generator prompt
        gen_prompt_obj = make_prompt_hypernymy(item, style="generator", shots="zero", variation=variation)
        prompt = gen_prompt_obj.prompt
        
        # Tokenize
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        token_texts = [tokenizer.decode([t]) for t in tokens]
        
        # Find noun1 (the subject noun) in the prompt
        noun1 = item.noun1.lower()
        
        # Try to find noun1 tokens
        noun1_tokens = tokenizer.encode(f" {noun1}", add_special_tokens=False)
        if len(noun1_tokens) > 0 and tokenizer.decode([noun1_tokens[0]]).strip() == "":
            noun1_tokens = noun1_tokens[1:]  # Remove space token if present
        
        # Find noun1 position in tokens (search for LAST occurrence)
        noun1_pos = None
        for j in range(len(tokens) - len(noun1_tokens) + 1):
            if tokens[j:j+len(noun1_tokens)] == noun1_tokens:
                noun1_pos = (j, j + len(noun1_tokens) - 1)
                # Don't break - keep searching to find the LAST occurrence
        
        if noun1_pos is None:
            # Try without space
            noun1_tokens = tokenizer.encode(noun1, add_special_tokens=False)
            for j in range(len(tokens) - len(noun1_tokens) + 1):
                if tokens[j:j+len(noun1_tokens)] == noun1_tokens:
                    noun1_pos = (j, j + len(noun1_tokens) - 1)
                    # Don't break - keep searching to find the LAST occurrence
        
        if noun1_pos is None:
            print(f"WARNING: Could not find noun '{noun1}' in prompt: {prompt}")
            continue
        
        # Check for anomalous cases with more than 2 tokens after noun
        noun_end_idx = noun1_pos[1]
        post_noun_tokens = tokens[noun_end_idx + 1:]
        if len(post_noun_tokens) > 2:
            print(f"\n*** ANOMALY FOUND ***")
            print(f"Item: {item}")
            print(f"Prompt: {prompt}")
            print(f"Noun1: '{noun1}' at position {noun1_pos}")
            print(f"All tokens: {token_texts}")
            print(f"Post-noun tokens ({len(post_noun_tokens)}): {[tokenizer.decode([t]) for t in post_noun_tokens]}")
            print("*" * 50)
        
        # Get tokens after the noun
        noun_end_idx = noun1_pos[1]
        post_noun_tokens = tokens[noun_end_idx + 1:]
        post_noun_text = [tokenizer.decode([t]) for t in post_noun_tokens]
        
        post_noun_sequences.append(post_noun_text)
        
        # Calculate absolute positions for each key position
        positions = {
            'before_noun': max(0, noun1_pos[0] - 1),
            'noun_first': noun1_pos[0],
            'noun_last': noun1_pos[1],
            'after_noun_1': min(len(tokens) - 1, noun1_pos[1] + 1),
            'after_noun_2': min(len(tokens) - 1, noun1_pos[1] + 2)
        }
        
        # Store absolute positions
        for pos_name, pos_idx in positions.items():
            absolute_positions[pos_name].append(pos_idx)
        
        # Store actual tokens at each position
        position_tokens['before_noun'].append(tokenizer.decode([tokens[positions['before_noun']]]))
        position_tokens['noun_first'].append(tokenizer.decode([tokens[positions['noun_first']]]))
        position_tokens['noun_last'].append(tokenizer.decode([tokens[positions['noun_last']]]))
        position_tokens['after_noun_1'].append(tokenizer.decode([tokens[positions['after_noun_1']]]))
        position_tokens['after_noun_2'].append(tokenizer.decode([tokens[positions['after_noun_2']]]))
        
        # Store detailed info for first few examples
        if i < 5:
            print(f"\n--- Example {i+1} ---")
            print(f"Prompt: {prompt}")
            print(f"Noun1: '{noun1}'")
            print(f"All tokens: {token_texts}")
            print(f"Noun position: {noun1_pos}")
            print(f"Absolute positions: {positions}")
            print(f"Tokens after noun: {post_noun_text}")
        
        # Debug anomalous cases where before_noun is not ' think'
        before_noun_token = tokenizer.decode([tokens[positions['before_noun']]])
        if before_noun_token != ' think':
            print(f"\n🚨 ANOMALY DETECTED - Example {i+1} 🚨")
            print(f"Before noun token: '{before_noun_token}' (expected ' think')")
            print(f"Prompt: {prompt}")
            print(f"Noun1: '{noun1}'")
            print(f"All tokens: {token_texts}")
            print(f"Noun position: {noun1_pos}")
            print(f"Before noun position: {positions['before_noun']}")
            print(f"Token at before_noun position: '{tokenizer.decode([tokens[positions['before_noun']]])}'")
            print(f"Full token sequence around noun:")
            start_idx = max(0, positions['before_noun'] - 3)
            end_idx = min(len(tokens), positions['after_noun_2'] + 3)
            for j in range(start_idx, end_idx):
                marker = " <-- BEFORE_NOUN" if j == positions['before_noun'] else ""
                marker += " <-- NOUN_START" if j == positions['noun_first'] else ""
                marker += " <-- NOUN_END" if j == positions['noun_last'] else ""
                marker += " <-- AFTER_1" if j == positions['after_noun_1'] else ""
                marker += " <-- AFTER_2" if j == positions['after_noun_2'] else ""
                print(f"    [{j}] '{tokenizer.decode([tokens[j]])}'{marker}")
            print("="*60)
            
            token_positions.append({
                'prompt': prompt,
                'noun1': noun1,
                'all_tokens': token_texts,
                'noun_pos': noun1_pos,
                'absolute_positions': positions,
                'post_noun_tokens': post_noun_text
            })
    
    # Analyze patterns
    print(f"\n{'='*60}")
    print("POST-NOUN TOKEN ANALYSIS")
    print(f"{'='*60}")
    
    # Count sequences
    sequence_counter = Counter(tuple(seq) for seq in post_noun_sequences if len(seq) > 0)
    
    print(f"\nMost common post-noun token sequences:")
    for seq, count in sequence_counter.most_common(10):
        print(f"  {seq} -> {count} times ({count/len(post_noun_sequences)*100:.1f}%)")
    
    # Analyze by position
    max_length = max(len(seq) for seq in post_noun_sequences if len(seq) > 0)
    
    print(f"\nToken frequency by position after noun:")
    for pos in range(min(5, max_length)):  # Look at first 5 positions
        tokens_at_pos = [seq[pos] for seq in post_noun_sequences if len(seq) > pos]
        token_counter = Counter(tokens_at_pos)
        print(f"\n  Position +{pos+1}:")
        for token, count in token_counter.most_common(5):
            print(f"    '{token}' -> {count} times ({count/len(tokens_at_pos)*100:.1f}%)")
    
    # Show length distribution
    lengths = [len(seq) for seq in post_noun_sequences]
    length_counter = Counter(lengths)
    print(f"\nSequence length distribution:")
    for length, count in sorted(length_counter.items()):
        print(f"  {length} tokens -> {count} times ({count/len(lengths)*100:.1f}%)")
    
    # Analyze absolute position distributions
    print(f"\n{'='*60}")
    print("ABSOLUTE POSITION DISTRIBUTIONS")
    print(f"{'='*60}")
    
    for pos_name, positions in absolute_positions.items():
        pos_counter = Counter(positions)
        pos_array = np.array(positions)
        
        print(f"\n{pos_name.upper().replace('_', ' ')}:")
        print(f"  Mean: {np.mean(pos_array):.1f}")
        print(f"  Std:  {np.std(pos_array):.1f}")
        print(f"  Min:  {np.min(pos_array)}")
        print(f"  Max:  {np.max(pos_array)}")
        print(f"  Most common positions:")
        for pos, count in pos_counter.most_common(5):
            print(f"    Position {pos}: {count} times ({count/len(positions)*100:.1f}%)")
    
    # Analyze token distributions at each position type
    print(f"\n{'='*60}")
    print("TOKEN DISTRIBUTIONS BY POSITION TYPE")
    print(f"{'='*60}")
    
    for pos_name, tokens_list in position_tokens.items():
        token_counter = Counter(tokens_list)
        print(f"\n{pos_name.upper().replace('_', ' ')}:")
        print(f"  Total examples: {len(tokens_list)}")
        print(f"  Unique tokens: {len(token_counter)}")
        print(f"  Most frequent tokens:")
        for token, count in token_counter.most_common(10):
            print(f"    '{token}': {count} times ({count/len(tokens_list)*100:.1f}%)")
    
    return post_noun_sequences, token_positions, absolute_positions, position_tokens

if __name__ == "__main__":
    # Test with kind-of variation - analyze ALL examples
    sequences, positions, abs_positions, pos_tokens = analyze_post_noun_tokens(variation="kind-of", n_samples=None, filter_both=True)
    
    print(len(sequences))

    print(f"\n{'='*60}")
    print("SUMMARY FOR POSITION DEFINITION")
    print(f"{'='*60}")
    print("Based on this analysis, we should define positions as:")
    print("1. 'before_noun': Token immediately before the subject noun")
    print("2. 'noun_first': First token of the subject noun")
    print("3. 'noun_last': Last token of the subject noun") 
    print("4. 'after_noun_1': First token after noun (likely 'are')")
    print("5. 'after_noun_2': Second token after noun (likely 'a')")
    print("6. 'after_noun_3': Third token after noun (if exists)")
    print("etc...")