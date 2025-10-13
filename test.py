import sys
sys.path.insert(0, "../rankalign/src")  # path to the rankalign source code

# Import dataloaders
from utils import (
    load_noun_pair_data,
    load_lambada_data, 
    load_triviaqa_data,
    load_swords_data,
    load_ifeval_data,
    # Prompt formatters
    make_prompt_hypernymy,
    make_prompt_lambada,
    make_prompt_triviaqa, 
    make_prompt_swords,
    make_prompt_ifeval,
    # Utility functions
    split_train_test,
    split_train_test_no_overlap,
    split_train_test_no_overlap_both,
    make_and_format_data,
    get_L_prompt,
    load_model,
    read_data,
    write_data
)

# Example usage of the imported functions
if __name__ == "__main__":
    import os
    
    print("Testing RankAlign imports and functionality...")
    
    # Change to the rankalign/src directory so relative paths work correctly
    original_cwd = os.getcwd()
    try:
        os.chdir("../rankalign/src")
        print(f"Changed working directory to: {os.getcwd()}")
        
        # Example 1: Load hypernym data
        print("\n1. Loading hypernym data...")
        try:
            L = load_noun_pair_data()
            print(f"Loaded {len(L)} hypernym pairs")
            L_train, L_test = split_train_test(L, seed=1, num_train=3000)
            print(f"Split into {len(L_train)} training and {len(L_test)} test examples")
            
            # Test prompt formatting
            if L_train:
                sample_item = L_train[0]
                prompt_gen = make_prompt_hypernymy(sample_item, style="generator", shots="zero")
                prompt_disc = make_prompt_hypernymy(sample_item, style="discriminator", shots="zero")
                print(f"Sample generator prompt: {prompt_gen.prompt[:100]}...")
                print(f"Sample discriminator prompt: {prompt_disc.prompt[:100]}...")
        except Exception as e:
            print(f"Error with hypernym data: {e}")
        
        # Example 2: Load lambada data 
        print("\n2. Loading lambada data...")
        try:
            L_train, L_test = load_lambada_data(seed=42, sample_negative=True)
            print(f"Loaded {len(L_train)} training and {len(L_test)} test examples")
            
            if L_train:
                sample_item = L_train[0]
                prompt = make_prompt_lambada(sample_item, style="generator", shots="zero")
                print(f"Sample lambada prompt: {prompt.prompt[:100]}...")
        except Exception as e:
            print(f"Error with lambada data: {e}")
        
        # Example 3: Use the unified data loader
        print("\n3. Testing unified data loader...")
        try:
            tasks = ['hypernym', 'trivia-qa', 'swords', 'lambada', 'ifeval']
            for task in tasks:
                try:
                    L_train, L_test, make_prompt = get_L_prompt(task, 'random', seed=42, sample_negative=True)
                    print(f"{task}: {len(L_train)} train, {len(L_test)} test examples")
                    if L_train:
                        sample_prompt = make_prompt(L_train[0], style="generator", shots="zero")
                        print(f"  Sample prompt: {sample_prompt.prompt[:80]}...")
                except Exception as e:
                    print(f"  Error with {task}: {e}")
        except Exception as e:
            print(f"Error with unified loader: {e}")
        
        print("\nAll imports and basic functionality tested!")
        
    finally:
        # Always restore the original working directory
        os.chdir(original_cwd)
        print(f"Restored working directory to: {os.getcwd()}")
