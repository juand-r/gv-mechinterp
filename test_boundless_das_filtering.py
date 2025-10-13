#!/usr/bin/env python3
"""
Quick test of the new boundless_das_hypernym.py filtering logic.
"""

import sys
import os

# Add rankalign to path
sys.path.insert(0, "../rankalign/src")
from utils import load_model

# Import our updated functions
from boundless_das_hypernym import load_hypernym_data, find_token_positions

def test_filtering():
    """Test the new filtering logic."""
    print("Testing Boundless DAS filtering...")
    
    # Test with filter_both=True (should get ~410 examples)
    print("\n=== Testing filter_both=True ===")
    data_both = load_hypernym_data(variation="kind-of", seed=0, filter_both=True, data_fraction=1.0)
    
    # Test with filter_both=False (should get more examples)
    print("\n=== Testing filter_both=False ===")
    data_single = load_hypernym_data(variation="kind-of", seed=0, filter_both=False, data_fraction=1.0)
    
    print(f"\nComparison:")
    print(f"filter_both=True:  {len(data_both)} examples")
    print(f"filter_both=False: {len(data_single)} examples")
    
    # CONSISTENCY CHECKS for filter_both=True
    if len(data_both) > 0:
        print(f"\n=== CONSISTENCY CHECKS (filter_both=True) ===")
        
        # Load tokenizer for consistency checking
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
        from utils import make_prompt_hypernymy
        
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
        
        print(f"Checking consistency across all {len(data_both)} examples...")
        
        for i, item in enumerate(data_both):
            # Generate prompt
            gen_prompt_obj = make_prompt_hypernymy(item, style="generator", shots="zero", variation="kind-of")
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
                print(f"Error processing example {i}: {e}")
                continue
        
        # Check prompt length consistency
        unique_lengths = set(prompt_lengths)
        print(f"\nPrompt Length Consistency:")
        print(f"  Unique prompt lengths: {sorted(unique_lengths)}")
        if len(unique_lengths) == 1:
            print(f"  ✅ Perfect consistency: All prompts have {list(unique_lengths)[0]} tokens")
        else:
            print(f"  ❌ Length variation detected!")
            from collections import Counter
            length_counts = Counter(prompt_lengths)
            for length, count in sorted(length_counts.items()):
                print(f"    {length} tokens: {count} examples ({count/len(prompt_lengths)*100:.1f}%)")
        
        # Check position consistency
        print(f"\nPosition Consistency:")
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
                from collections import Counter
                pos_counts = Counter(indices)
                for pos, count in sorted(pos_counts.items()):
                    print(f"      Position {pos}: {count} examples ({count/len(indices)*100:.1f}%)")
            
            # For structural tokens, check token consistency
            if pos_name in ['think', 'are', 'a']:
                if len(unique_tokens) == 1:
                    print(f"    ✅ Perfect token consistency: always '{list(unique_tokens)[0]}'")
                else:
                    print(f"    ❌ Token variation detected: {unique_tokens}")
            else:  # For 'noun', expect variation
                print(f"    📊 {len(unique_tokens)} unique nouns (expected variation)")
        
        print(f"\n=== SUMMARY ===")
        if len(unique_lengths) == 1 and all(len(set(position_indices[pos])) == 1 for pos in ['think', 'are', 'a']):
            print("✅ PERFECT CONSISTENCY: Ready for Boundless DAS!")
        else:
            print("❌ CONSISTENCY ISSUES: May need further filtering")
    
    # Test position finding for both modes
    if len(data_both) > 0:
        item = data_both[0]
        print(f"\n=== Testing position finding ===")
        print(f"Sample noun: '{item.noun1}'")
        
        # Load tokenizer just for position testing
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
        
        # Test single-token mode
        from utils import make_prompt_hypernymy
        gen_prompt_obj = make_prompt_hypernymy(item, style="generator", shots="zero", variation="kind-of")
        prompt = gen_prompt_obj.prompt
        
        print(f"\nPositions with filter_both=True:")
        positions_both = find_token_positions(tokenizer, prompt, item.noun1, item.noun2, filter_both=True)
        for pos_name, pos_idx in positions_both.items():
            token = tokenizer.decode([tokenizer.encode(prompt, add_special_tokens=False)[pos_idx]])
            print(f"  {pos_name}: {pos_idx} -> '{token}'")
        
        print(f"\nPositions with filter_both=False:")
        positions_single = find_token_positions(tokenizer, prompt, item.noun1, item.noun2, filter_both=False)
        for pos_name, pos_idx in positions_single.items():
            token = tokenizer.decode([tokenizer.encode(prompt, add_special_tokens=False)[pos_idx]])
            print(f"  {pos_name}: {pos_idx} -> '{token}'")

if __name__ == "__main__":
    test_filtering()