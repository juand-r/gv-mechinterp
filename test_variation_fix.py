import sys
sys.path.insert(0, "../rankalign/src")

from utils import get_L_prompt
import os

# Test the variation parameter conversion
if __name__ == "__main__":
    original_cwd = os.getcwd()
    try:
        os.chdir("../rankalign/src")
        
        print("Testing variation parameter conversion...")
        
        # Test string "0" -> int 0
        print("\n1. Testing string '0' -> int 0:")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', 'random', seed=42, variation="0")
        sample_item = L_train[0]
        prompt_0 = make_prompt(sample_item, style="generator", shots="zero")
        print(f"Variation '0': {prompt_0.prompt[:80]}...")
        
        # Test string "1" -> int 1
        print("\n2. Testing string '1' -> int 1:")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', 'random', seed=42, variation="1")
        prompt_1 = make_prompt(sample_item, style="generator", shots="zero")
        print(f"Variation '1': {prompt_1.prompt[:80]}...")
        
        # Test string "2" -> int 2
        print("\n3. Testing string '2' -> int 2:")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', 'random', seed=42, variation="2")
        prompt_2 = make_prompt(sample_item, style="generator", shots="zero")
        print(f"Variation '2': {prompt_2.prompt[:80]}...")
        
        # Test string "kind-of" -> stays as string
        print("\n4. Testing string 'kind-of' -> stays as string:")
        try:
            L_train, L_test, make_prompt = get_L_prompt('hypernym', 'random', seed=42, variation="kind-of")
            prompt_kindof = make_prompt(sample_item, style="generator", shots="zero")
            print(f"Variation 'kind-of': {prompt_kindof.prompt[:80]}...")
        except Exception as e:
            print(f"Expected error for 'kind-of' (if not implemented yet): {e}")
        
        # Test integer input directly
        print("\n5. Testing direct integer input:")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', 'random', seed=42, variation=1)
        prompt_int = make_prompt(sample_item, style="generator", shots="zero")
        print(f"Variation 1 (int): {prompt_int.prompt[:80]}...")
        
    finally:
        os.chdir(original_cwd)
        
    print("\nVariation parameter conversion test completed!")