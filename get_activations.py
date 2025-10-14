import argparse
import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import gc
from pathlib import Path

# Add parent directory to path to import utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../rankalign/src"))

from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import get_L_prompt, load_model

device = torch.device("cuda" if torch.cuda.is_available() else "mps")


def extract_activations(prompt, model, tokenizer, device, is_chat=False):
    """
    Extract activations from all layers for the last token position of a given prompt.
    
    Args:
        prompt: Input text prompt
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        device: Device to run on
        is_chat: Whether model is a chat model
    
    Returns:
        activations: Dictionary with layer activations {layer_idx: activation_tensor}
    """
    with torch.no_grad():
        if is_chat:
            message = [
                {"role": "system", "content": "Answer directly without explanation."},
                {"role": "user", "content": prompt},
            ]
            input_ids = tokenizer.apply_chat_template(
                message, add_generation_prompt=True, return_tensors="pt", 
                tokenize=True, return_dict=False
            )[0].tolist()
        else:
            input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0].tolist()
        
        # Get the last token position
        last_token_pos = len(input_ids) - 1
        
        # Forward pass with output_hidden_states=True to get all layer activations
        outputs = model(
            torch.tensor([input_ids]).to(device), 
            output_hidden_states=True
        )
        
        # Extract activations from all layers
        activations = {}
        for layer_idx, hidden_state in enumerate(outputs.hidden_states):
            # Get activation for the last token position
            # hidden_state shape: [batch_size, seq_len, hidden_dim]
            last_token_activation = hidden_state[0, last_token_pos, :].cpu().numpy()
            activations[layer_idx] = last_token_activation
            
    return activations


def load_model_with_gemma_support(model_path, device):
    """
    Load model with special handling for Gemma models and local directories.
    """
    print(f"Loading model from: {model_path}")
    
    # Check if it's a local directory
    if os.path.exists(model_path) and os.path.isdir(model_path):
        print("Loading from local directory...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Check if it's a Gemma model based on config
        config_path = os.path.join(model_path, "config.json")
        if os.path.exists(config_path):
            import json
            with open(config_path, 'r') as f:
                config = json.load(f)
            model_type = config.get("model_type", "").lower()
            if "gemma" in model_type:
                print("Detected Gemma model, using eager attention implementation")
                model = AutoModelForCausalLM.from_pretrained(
                    model_path, 
                    attn_implementation="eager", 
                    torch_dtype=torch.float16
                ).to(device)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path, 
                    torch_dtype=torch.float16
                ).to(device)
        else:
            # Fallback to standard loading
            model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                torch_dtype=torch.float16
            ).to(device)
    else:
        # Load from HuggingFace Hub
        print("Loading from HuggingFace Hub...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        if 'gemma' in model_path.lower():
            print("Detected Gemma model, using eager attention implementation")
            model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                attn_implementation="eager", 
                torch_dtype=torch.float16
            ).to(device)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                torch_dtype=torch.float16
            ).to(device)
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    return model, tokenizer


def main(args):
    """Main function to extract activations for generator and discriminator prompts."""
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model and tokenizer with Gemma support
    model, tokenizer = load_model_with_gemma_support(args.model, device)
    
    # Determine if model is chat model
    model_is_chat = False
    if 'instruct' in args.model.lower() or 'chat' in args.model.lower():
        model_is_chat = True
        print("Model is chat model!")
    
    # Load dataset
    print(f"Loading {args.task} dataset...")
    L_train, L_test, make_prompt = get_L_prompt(
        args.task, args.split_type, args.seed, 
        sample_negative=args.sample_negative
    )
    
    # Choose train or test set
    if args.train:
        dataset = L_train
        split_name = "train"
    else:
        dataset = L_test
        split_name = "test"
    
    # Limit number of samples if specified
    if args.num_samples > 0:
        args.num_samples = min(args.num_samples, len(dataset))
        dataset = dataset[:args.num_samples]
    
    print(f"Processing {len(dataset)} samples from {split_name} set")
    
    # Initialize storage for activations
    generator_activations = []
    discriminator_activations = []
    
    # Process each sample
    for i, item in enumerate(tqdm(dataset, desc="Extracting activations")):
        try:
            # Generate prompts
            prompt_gen = make_prompt(item, style='generator', shots=args.gen_shots).prompt
            prompt_disc = make_prompt(item, style='discriminator', shots=args.disc_shots).prompt
            
            # Extract activations for generator prompt
            gen_activations = extract_activations(
                prompt_gen, model, tokenizer, device, is_chat=model_is_chat
            )
            generator_activations.append(gen_activations)
            
            # Extract activations for discriminator prompt
            disc_activations = extract_activations(
                prompt_disc, model, tokenizer, device, is_chat=model_is_chat
            )
            discriminator_activations.append(disc_activations)
            
            # Clear cache periodically to avoid memory issues
            if i % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
    
    # Convert to numpy arrays and save
    print("Converting to numpy arrays and saving...")
    
    # Get number of layers from first sample
    num_layers = len(generator_activations[0])
    hidden_dim = generator_activations[0][0].shape[0]
    num_samples = len(generator_activations)
    
    print(f"Found {num_layers} layers with hidden dimension {hidden_dim}")
    
    # Create arrays for all activations
    gen_activations_array = np.zeros((num_samples, num_layers, hidden_dim))
    disc_activations_array = np.zeros((num_samples, num_layers, hidden_dim))
    
    # Fill arrays
    for i in range(num_samples):
        for layer_idx in range(num_layers):
            gen_activations_array[i, layer_idx, :] = generator_activations[i][layer_idx]
            disc_activations_array[i, layer_idx, :] = discriminator_activations[i][layer_idx]
    
    # Create filenames
    model_name = args.model.split('/')[-1].replace('/', '-')
    gen_filename = f"{args.task}_{split_name}_{model_name}_generator_activations.npy"
    disc_filename = f"{args.task}_{split_name}_{model_name}_discriminator_activations.npy"
    
    gen_path = os.path.join(args.output_dir, gen_filename)
    disc_path = os.path.join(args.output_dir, disc_filename)
    
    # Save activations
    np.save(gen_path, gen_activations_array)
    np.save(disc_path, disc_activations_array)
    
    print(f"Saved generator activations to: {gen_path}")
    print(f"Saved discriminator activations to: {disc_path}")
    print(f"Generator activations shape: {gen_activations_array.shape}")
    print(f"Discriminator activations shape: {disc_activations_array.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract activations from model layers")
    parser.add_argument("--model", type=str, required=True, help="model directory or hf model name")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for shuffling the data.")
    parser.add_argument("--disc-shots", type=str, default='few', help="'zero' vs 'few'")
    parser.add_argument("--gen-shots", type=str, default='zero', help="'zero' vs 'few'")
    parser.add_argument("--train", action="store_true", default=False, help="use train or test set?")
    parser.add_argument("--split_type", type=str, default='random', help="'random' vs 'hyper' vs 'both'")
    parser.add_argument("--task", type=str, default='hypernym', help="hypernym, trivia-qa, etc")
    parser.add_argument("--sample_negative", action="store_true", default=False, help="whether to sample negative examples when loading trivia-qa or lambada")
    parser.add_argument("--output_dir", type=str, default='outputs/activations', help="output directory")
    parser.add_argument("--num_samples", type=int, default=100, help="number of samples to get activations for")

    args = parser.parse_args()
    main(args)
