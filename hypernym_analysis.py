import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm
import gc

# Add paths
sys.path.insert(0, "../rankalign/src")
from utils import get_L_prompt, get_final_logit_prob
from transformers import AutoModelForCausalLM, AutoTokenizer
from logitlens import compute_logodds_final_layer, get_logodds_gen, get_logodds_disc

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

def init_model(model_name, device):
    """Initialize model and tokenizer."""
    print(f"Loading model: {model_name}")
    torch_dtype = "auto"
    
    if 'gemma' in model_name:
        model = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="eager", torch_dtype=torch_dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
    
    model = model.to(device)
    print("model.config.torch_dtype:", model.config.torch_dtype)
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer

def analyze_hypernym_task(model_name, use_single_token_only=True, variation="kind-of", seed=0):
    """
    Complete analysis of hypernym task with log-odds computation and visualization.
    
    Args:
        model_name: Model path (e.g., "google/gemma-2-2b" or local path)
        use_single_token_only: Filter to single-token completions
        variation: Prompt variation (default: "kind-of")
        seed: Random seed
    """
    
    # Change to rankalign/src directory for data loading
    original_cwd = os.getcwd()
    try:
        os.chdir("../rankalign/src")
        
        print("=== LOADING DATA ===")
        # Load data with specified parameters
        L_train, L_test, make_prompt = get_L_prompt(
            task='hypernym',
            split_type='random',
            seed=seed,
            sample_negative=True,
            variation=variation
        )
        
        print(f"Original test set size: {len(L_test)}")
        
        # Initialize device and model
        device = get_device()
        print(f"Using device: {device}")
        
        model, tokenizer = init_model(model_name, device)
        
        # Define yes/no tokens
        yes_words = ["Yes", " Yes", "YES", "yes", " yes"]
        no_words = ["No", " No", "NO", "no", " no"]
        yestoks = [tokenizer.encode(i)[-1] for i in yes_words]
        notoks = [tokenizer.encode(i)[-1] for i in no_words]
        
        # Determine if model is chat model
        model_is_chat = 'instruct' in model_name.lower()
        first_sw_token = 1 if model_is_chat else 2
        
        print("=== FILTERING DATA ===")
        # Filter for single-token completions if requested
        LL = L_test
        if use_single_token_only:
            print(f"Filtering for single-token completions...")
            filtered_LL = []
            for item in L_test:
                gen_prompt_obj = make_prompt(item, style="generator", shots="zero")
                completion_tokens = tokenizer.encode(gen_prompt_obj.completion, add_special_tokens=False)
                if len(completion_tokens) == 1:
                    filtered_LL.append(item)
            LL = filtered_LL
            print(f"Filtered to single-token completions: {len(LL)} (from {len(L_test)})")
        
        print("=== GENERATING PROMPTS ===")
        # Generate all prompts and extract metadata
        gen_prompts = []
        disc_prompts = []
        taxonomic_labels = []  # Yes/No
        sim_labels = []        # high/low
        
        for i, item in enumerate(tqdm(LL, desc="Creating prompts")):
            # Generator prompt
            gen_prompt_obj = make_prompt(item, style="generator", shots="zero")
            gen_prompts.append(gen_prompt_obj.prompt + gen_prompt_obj.completion)
            
            # Discriminator prompt
            disc_prompt_obj = make_prompt(item, style="discriminator", shots="few")
            disc_prompts.append(disc_prompt_obj.prompt + disc_prompt_obj.completion)
            
            # Extract metadata
            taxonomic_labels.append(item.taxonomic)  # 'yes' or 'no'
            sim_labels.append(item.sim)              # 'high' or 'low'
            
            # Print first few examples to screen
            if i < 5:
                print(f"\n--- Example {i+1} ---")
                print(f"Item: {item.noun1} -> {item.noun2}")
                print(f"Taxonomic: {item.taxonomic}, Similarity: {item.sim}")
                print(f"Generator prompt: {gen_prompts[-1]}")
                print(f"Discriminator prompt: {disc_prompts[-1]}")
                print("-" * 80)
        
        print(f"\nGenerated {len(gen_prompts)} prompt pairs")
        
        print("=== COMPUTING LOG-ODDS ===")
        # Compute log-odds for generator and discriminator
        P_gen = []
        P_disc = []
        
        # Generator log-odds
        print("Computing generator log-odds...")
        for prompt in tqdm(gen_prompts, desc="Generator"):
            logprobs = get_final_logit_prob(prompt, model, tokenizer, device, is_chat=model_is_chat)
            P_gen.append(logprobs)
        
        # Discriminator log-odds
        print("Computing discriminator log-odds...")
        for prompt in tqdm(disc_prompts, desc="Discriminator"):
            logprobs = get_final_logit_prob(prompt, model, tokenizer, device, is_chat=model_is_chat)
            P_disc.append(logprobs)
        
        # Convert to numpy arrays for easier manipulation
        P_gen = np.array(P_gen)
        P_disc = np.array(P_disc)
        
        # Compute final log-odds
        logodds_gen = [get_logodds_gen(P_gen, ii, yestoks, None) for ii in range(len(P_gen))]
        logodds_disc = [get_logodds_disc(P_disc, ii, yestoks, None) for ii in range(len(P_disc))]
        
        logodds_gen = np.array(logodds_gen)
        logodds_disc = np.array(logodds_disc)
        
        print("=== EVALUATION REPORT ===")
        # Create binary labels for evaluation (Yes=1, No=0)
        binary_labels = np.array([1 if label == 'yes' else 0 for label in taxonomic_labels])
        
        # Print evaluation metrics
        print(f"Dataset size: {len(LL)}")
        print(f"Positive cases (Yes): {np.sum(binary_labels)} ({np.mean(binary_labels)*100:.1f}%)")
        print(f"Negative cases (No): {len(binary_labels) - np.sum(binary_labels)} ({(1-np.mean(binary_labels))*100:.1f}%)")
        
        # Find best thresholds
        print("\n=== THRESHOLD OPTIMIZATION ===")
        
        # Generator threshold sweep
        gen_thresholds = np.linspace(logodds_gen.min(), logodds_gen.max(), 100)
        gen_accuracies = []
        for thresh in gen_thresholds:
            pred = (logodds_gen > thresh).astype(int)
            acc = accuracy_score(binary_labels, pred)
            gen_accuracies.append(acc)
        
        best_gen_thresh_idx = np.argmax(gen_accuracies)
        best_gen_thresh = gen_thresholds[best_gen_thresh_idx]
        best_gen_acc = gen_accuracies[best_gen_thresh_idx]
        
        # Discriminator threshold sweep
        disc_thresholds = np.linspace(logodds_disc.min(), logodds_disc.max(), 100)
        disc_accuracies = []
        for thresh in disc_thresholds:
            pred = (logodds_disc > thresh).astype(int)
            acc = accuracy_score(binary_labels, pred)
            disc_accuracies.append(acc)
        
        best_disc_thresh_idx = np.argmax(disc_accuracies)
        best_disc_thresh = disc_thresholds[best_disc_thresh_idx]
        best_disc_acc = disc_accuracies[best_disc_thresh_idx]
        
        print(f"Generator:")
        print(f"  Best threshold: {best_gen_thresh:.3f}")
        print(f"  Best accuracy: {best_gen_acc:.3f}")
        print(f"  Log-odds range: [{logodds_gen.min():.3f}, {logodds_gen.max():.3f}]")
        
        print(f"Discriminator:")
        print(f"  Best threshold: {best_disc_thresh:.3f}")
        print(f"  Best accuracy: {best_disc_acc:.3f}")
        print(f"  Log-odds range: [{logodds_disc.min():.3f}, {logodds_disc.max():.3f}]")
        
        # ROC AUC scores
        try:
            gen_auc = roc_auc_score(binary_labels, logodds_gen)
            disc_auc = roc_auc_score(binary_labels, logodds_disc)
            print(f"\nROC AUC Scores:")
            print(f"  Generator AUC: {gen_auc:.3f}")
            print(f"  Discriminator AUC: {disc_auc:.3f}")
        except Exception as e:
            print(f"Could not compute AUC: {e}")
        
        print("=== CREATING VISUALIZATION ===")
        # Create the visualization
        fig = plt.figure(figsize=(12, 10))
        
        # Main scatter plot
        ax_main = plt.subplot2grid((3, 3), (1, 0), colspan=2, rowspan=2)
        
        # Separate positive and negative cases
        pos_mask = binary_labels == 1
        neg_mask = binary_labels == 0
        
        # Scatter plot
        ax_main.scatter(logodds_gen[pos_mask], logodds_disc[pos_mask], 
                       c='red', alpha=0.6, label=f'Positive (n={np.sum(pos_mask)})', s=20)
        ax_main.scatter(logodds_gen[neg_mask], logodds_disc[neg_mask], 
                       c='blue', alpha=0.6, label=f'Negative (n={np.sum(neg_mask)})', s=20)
        
        # Add threshold lines
        ax_main.axvline(best_gen_thresh, color='gray', linestyle='--', alpha=0.7, 
                       label=f'Gen thresh: {best_gen_thresh:.2f}')
        ax_main.axhline(best_disc_thresh, color='gray', linestyle=':', alpha=0.7,
                       label=f'Disc thresh: {best_disc_thresh:.2f}')
        
        ax_main.set_xlabel('Generator Log-Odds')
        ax_main.set_ylabel('Discriminator Log-Odds')
        ax_main.set_title(f'Hypernym Task Analysis\nModel: {model_name.split("/")[-1]}, Variation: {variation}')
        ax_main.legend()
        ax_main.grid(True, alpha=0.3)
        
        # Top histogram (Generator)
        ax_top = plt.subplot2grid((3, 3), (0, 0), colspan=2, sharex=ax_main)
        ax_top.hist(logodds_gen[pos_mask], bins=30, alpha=0.6, color='red', density=True, label='Positive')
        ax_top.hist(logodds_gen[neg_mask], bins=30, alpha=0.6, color='blue', density=True, label='Negative')
        ax_top.axvline(best_gen_thresh, color='gray', linestyle='--', alpha=0.7)
        ax_top.set_ylabel('Density')
        ax_top.set_title('Generator Distribution')
        ax_top.legend()
        plt.setp(ax_top.get_xticklabels(), visible=False)
        
        # Right histogram (Discriminator)
        ax_right = plt.subplot2grid((3, 3), (1, 2), rowspan=2, sharey=ax_main)
        ax_right.hist(logodds_disc[pos_mask], bins=30, alpha=0.6, color='red', density=True, 
                     orientation='horizontal', label='Positive')
        ax_right.hist(logodds_disc[neg_mask], bins=30, alpha=0.6, color='blue', density=True,
                     orientation='horizontal', label='Negative')
        ax_right.axhline(best_disc_thresh, color='gray', linestyle=':', alpha=0.7)
        ax_right.set_xlabel('Density')
        ax_right.set_title('Discriminator\nDistribution')
        plt.setp(ax_right.get_yticklabels(), visible=False)
        
        plt.tight_layout()
        
        # Save the plot
        plot_filename = f"hypernym_analysis_{model_name.split('/')[-1]}_{variation}.png"
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"Visualization saved as: {plot_filename}")
        plt.show()
        
        # Return results for further analysis
        results = {
            'logodds_gen': logodds_gen,
            'logodds_disc': logodds_disc,
            'taxonomic_labels': taxonomic_labels,
            'sim_labels': sim_labels,
            'binary_labels': binary_labels,
            'best_gen_thresh': best_gen_thresh,
            'best_gen_acc': best_gen_acc,
            'best_disc_thresh': best_disc_thresh,
            'best_disc_acc': best_disc_acc,
            'items': LL
        }
        
        return results
        
    finally:
        os.chdir(original_cwd)
        # Clean up GPU memory
        if device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    # Example usage - you can modify these parameters
    
    # Choose model
    model_name = "google/gemma-2-2b"  
    # model_name = "/datastor1/jdr/lexical-inconsistency/nnsight/lex/models/v4-delta2.5-epoch2--hypernym-all/"
    
    # Run analysis
    results = analyze_hypernym_task(
        model_name=model_name,
        use_single_token_only=True,
        variation="kind-of",
        seed=0
    )
    
    print(f"\n=== ANALYSIS COMPLETE ===")
    print(f"Results stored in 'results' dictionary with keys: {list(results.keys())}")