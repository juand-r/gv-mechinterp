import sys
import os
sys.path.insert(0, "../rankalign/src")

from utils import get_L_prompt
from transformers import AutoTokenizer

def test_single_token_filter():
    """Test the single-token filtering functionality."""
    
    # Change to rankalign/src directory for data loading
    original_cwd = os.getcwd()
    try:
        os.chdir("../rankalign/src")
        
        # Load data
        L_train, L_test, make_prompt = get_L_prompt(
            task='hypernym', 
            split_type='random', 
            seed=42, 
            sample_negative=True, 
            variation='kind-of'
        )
        
        # Load tokenizer (using a common model for testing)
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
        
        print(f"Original test set size: {len(L_test)}")
        
        # Initialize counters for all combinations
        single_token_items = []
        multi_token_items = []
        
        # Breakdown by taxonomic (positive/negative) and similarity (high/low)
        breakdown = {
            'total': {'pos_high': 0, 'pos_low': 0, 'neg_high': 0, 'neg_low': 0},
            'single_token': {'pos_high': 0, 'pos_low': 0, 'neg_high': 0, 'neg_low': 0},
            'multi_token': {'pos_high': 0, 'pos_low': 0, 'neg_high': 0, 'neg_low': 0}
        }
        
        print("Checking all items for single-token completions and data breakdown...")
        for item in L_test:  # Check ALL items
            gen_prompt_obj = make_prompt(item, style="generator", shots="zero")
            completion_tokens = tokenizer.encode(gen_prompt_obj.completion, add_special_tokens=False)
            
            # Determine category
            is_positive = item.taxonomic == 'yes'
            is_high_sim = item.sim == 'high'
            
            # Get the right key for breakdown
            if is_positive and is_high_sim:
                key = 'pos_high'
            elif is_positive and not is_high_sim:
                key = 'pos_low'
            elif not is_positive and is_high_sim:
                key = 'neg_high'
            else:
                key = 'neg_low'
            
            # Update total counts
            breakdown['total'][key] += 1
            
            if len(completion_tokens) == 1:
                single_token_items.append((item, gen_prompt_obj, completion_tokens))
                breakdown['single_token'][key] += 1
            else:
                multi_token_items.append((item, gen_prompt_obj, completion_tokens))
                breakdown['multi_token'][key] += 1
        
        print(f"\n=== OVERALL STATISTICS ===")
        print(f"Total items: {len(L_test)}")
        print(f"Single-token completions: {len(single_token_items)} ({len(single_token_items)/len(L_test)*100:.1f}%)")
        print(f"Multi-token completions: {len(multi_token_items)} ({len(multi_token_items)/len(L_test)*100:.1f}%)")
        
        print(f"\n=== BREAKDOWN BY CATEGORY ===")
        categories = [
            ('pos_high', 'Positive + High Similarity'),
            ('pos_low', 'Positive + Low Similarity'), 
            ('neg_high', 'Negative + High Similarity'),
            ('neg_low', 'Negative + Low Similarity')
        ]
        
        for key, desc in categories:
            total = breakdown['total'][key]
            single = breakdown['single_token'][key]
            multi = breakdown['multi_token'][key]
            single_pct = (single/total*100) if total > 0 else 0
            
            print(f"\n{desc}:")
            print(f"  Total: {total}")
            print(f"  Single-token: {single} ({single_pct:.1f}%)")
            print(f"  Multi-token: {multi} ({(multi/total*100) if total > 0 else 0:.1f}%)")
        
        print(f"\n=== SUMMARY TABLE ===")
        print(f"{'Category':<25} {'Total':<8} {'Single':<8} {'Multi':<8} {'Single%':<8}")
        print("-" * 65)
        for key, desc in categories:
            total = breakdown['total'][key]
            single = breakdown['single_token'][key]
            multi = breakdown['multi_token'][key]
            single_pct = (single/total*100) if total > 0 else 0
            print(f"{desc:<25} {total:<8} {single:<8} {multi:<8} {single_pct:<8.1f}%")
        
        # Calculate percentages within single-token cases only
        total_single_tokens = len(single_token_items)
        pos_high_single = breakdown['single_token']['pos_high'] 
        pos_low_single = breakdown['single_token']['pos_low']
        neg_high_single = breakdown['single_token']['neg_high']
        neg_low_single = breakdown['single_token']['neg_low']
        
        total_pos_single = pos_high_single + pos_low_single
        total_neg_single = neg_high_single + neg_low_single
        
        print(f"\n=== SINGLE-TOKEN COMPOSITION ===")
        print(f"Out of {total_single_tokens} single-token completions:")
        print(f"\nBy Taxonomic Relation:")
        print(f"  Positive: {total_pos_single} ({total_pos_single/total_single_tokens*100:.1f}%)")
        print(f"  Negative: {total_neg_single} ({total_neg_single/total_single_tokens*100:.1f}%)")
        
        print(f"\nBy Category (% of single-token cases):")
        print(f"  Positive + High Sim: {pos_high_single} ({pos_high_single/total_single_tokens*100:.1f}%)")
        print(f"  Positive + Low Sim:  {pos_low_single} ({pos_low_single/total_single_tokens*100:.1f}%)")
        print(f"  Negative + High Sim: {neg_high_single} ({neg_high_single/total_single_tokens*100:.1f}%)")
        print(f"  Negative + Low Sim:  {neg_low_single} ({neg_low_single/total_single_tokens*100:.1f}%)")
        
        print(f"\n=== SINGLE-TOKEN DISTRIBUTION TABLE ===")
        print(f"{'Category':<25} {'Count':<8} {'% of Single-Token':<15}")
        print("-" * 50)
        single_categories = [
            ('pos_high', 'Positive + High Sim', pos_high_single),
            ('pos_low', 'Positive + Low Sim', pos_low_single),
            ('neg_high', 'Negative + High Sim', neg_high_single),
            ('neg_low', 'Negative + Low Sim', neg_low_single)
        ]
        
        for key, desc, count in single_categories:
            pct = (count/total_single_tokens*100) if total_single_tokens > 0 else 0
            print(f"{desc:<25} {count:<8} {pct:<15.1f}%")
        
        # Show examples
        if single_token_items:
            print(f"\nSingle-token examples:")
            for i, (item, prompt_obj, tokens) in enumerate(single_token_items[:3]):
                decoded_token = tokenizer.decode(tokens[0])
                print(f"  {i+1}. '{prompt_obj.completion}' -> token: {tokens[0]} ('{decoded_token}')")
                print(f"     Full prompt: {prompt_obj.prompt}")
        
        if multi_token_items:
            print(f"\nMulti-token examples:")
            for i, (item, prompt_obj, tokens) in enumerate(multi_token_items[:3]):
                decoded_tokens = [tokenizer.decode([t]) for t in tokens]
                print(f"  {i+1}. '{prompt_obj.completion}' -> {len(tokens)} tokens: {tokens}")
                print(f"     Decoded: {decoded_tokens}")
                print(f"     Full prompt: {prompt_obj.prompt}")
                
    finally:
        os.chdir(original_cwd)

if __name__ == "__main__":
    test_single_token_filter()