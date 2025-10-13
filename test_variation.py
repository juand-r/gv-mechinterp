import sys
sys.path.insert(0, "../rankalign/src")

from utils import get_L_prompt
import os

# Test the variation parameter
if __name__ == "__main__":
    original_cwd = os.getcwd()
    try:
        os.chdir("../rankalign/src")
        
        print("Testing variation parameter...")
        
        # Test default behavior (variation=0)
        print("\n1. Default behavior (variation=0):")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', 'random', seed=42, sample_negative=True)
        sample_item = L_train[0]
        prompt_default = make_prompt(sample_item, style="generator", shots="zero")
        print(f"Default prompt: {prompt_default.prompt[:100]}...")
        
        # Test with variation=1
        print("\n2. With variation=1:")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', 'random', seed=42, sample_negative=True, variation=1)
        prompt_var1 = make_prompt(sample_item, style="generator", shots="zero")
        print(f"Variation 1 prompt: {prompt_var1.prompt[:100]}...")
        
        # Test with variation=2
        print("\n3. With variation=2:")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', 'random', seed=42, sample_negative=True, variation=2)
        prompt_var2 = make_prompt(sample_item, style="generator", shots="zero")
        print(f"Variation 2 prompt: {prompt_var2.prompt[:100]}...")
        
        # Verify non-hypernym tasks still work
        print("\n4. Testing non-hypernym task (should be unaffected):")
        L_train, L_test, make_prompt = get_L_prompt('lambada', 'random', seed=42, sample_negative=True, variation=5)
        sample_item = L_train[0]
        prompt_lambada = make_prompt(sample_item, style="generator", shots="zero")
        print(f"Lambada prompt: {prompt_lambada.prompt[:80]}...")
        
    finally:
        os.chdir(original_cwd)
        
    print("\nVariation parameter test completed!")