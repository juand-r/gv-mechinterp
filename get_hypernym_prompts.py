import sys
import os
sys.path.insert(0, "../rankalign/src")

from utils import get_L_prompt

def get_hypernym_prompt_pairs(variation='kind-of', seed=0, split_type='random', sample_negative=True, use_train=False):
    """
    Get list of tuples (gen-prompt, disc-prompt) for hypernym task.
    
    Args:
        variation: Variation parameter for prompt formatting (default: 'kind-of')
        seed: Random seed (default: 0)
        split_type: Split type for data (default: 'random')
        sample_negative: Whether to sample negative examples (default: True)
        use_train: Whether to use train split (True) or test split (False)
    
    Returns:
        List of tuples: [(gen_prompt, disc_prompt), ...]
    """
    
    # Change to rankalign/src directory for data loading
    original_cwd = os.getcwd()
    try:
        os.chdir("../rankalign/src")
        
        # Get data and prompt function
        L_train, L_test, make_prompt = get_L_prompt(
            task='hypernym', 
            split_type=split_type, 
            seed=seed, 
            sample_negative=sample_negative, 
            variation=variation
        )
        
        # Choose dataset
        dataset = L_train if use_train else L_test
        
        # Generate prompt pairs
        prompt_pairs = []
        for item in dataset:
            # Generate generator prompt
            gen_prompt_obj = make_prompt(item, style="generator", shots="zero")
            gen_prompt = gen_prompt_obj.prompt# + gen_prompt_obj.completion
            
            # Generate discriminator prompt  
            disc_prompt_obj = make_prompt(item, style="discriminator", shots="few")
            disc_prompt = disc_prompt_obj.prompt# + disc_prompt_obj.completion
            
            prompt_pairs.append((gen_prompt, disc_prompt))
        
        return prompt_pairs
        
    finally:
        os.chdir(original_cwd)

if __name__ == "__main__":
    # Get the prompt pairs
    prompt_pairs = get_hypernym_prompt_pairs(variation='kind-of', seed=0)
    
    print(f"Generated {len(prompt_pairs)} hypernym prompt pairs with variation='kind-of'")
    print("\nFirst 3 examples:")
    
    for i, (gen_prompt, disc_prompt) in enumerate(prompt_pairs[:3]):
        print(f"\n--- Example {i+1} ---")
        print(f"Generator prompt: {gen_prompt}")
        print(f"Discriminator prompt: {disc_prompt}")
        print("-" * 80)
    
    # Return the list for use in other scripts
    # prompt_pairs is now available as a list of tuples