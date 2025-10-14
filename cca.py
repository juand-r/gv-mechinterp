import numpy as np
# from cca_zoo.linear import CCA
from sklearn.cross_decomposition import CCA
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

def main(args):
    # Load 3D activation arrays
    gen_activations = np.load(args.gen_activations)
    disc_activations = np.load(args.disc_activations)
    
    print(f"Original generator activations shape: {gen_activations.shape}")
    print(f"Original discriminator activations shape: {disc_activations.shape}")
    
    # Reshape 3D arrays to 2D for CCA
    # From (num_samples, num_layers, hidden_dim) to (num_samples, num_layers * hidden_dim)
    # num_samples, num_layers, hidden_dim = gen_activations.shape
    
    # gen_2d = gen_activations.reshape(num_samples, -1)
    # disc_2d = disc_activations.reshape(num_samples, -1)


    # print(f"Reshaped generator activations shape: {gen_2d.shape}")
    # print(f"Reshaped discriminator activations shape: {disc_2d.shape}")
    
    # n_components = min(gen_2d.shape[0], disc_2d.shape[0])
    # # Run CCA on 2D arrays
    # linear_cca = CCA(n_components=n_components)
    # linear_cca.fit(gen_2d, disc_2d)

    # X_c, Y_c = linear_cca.transform(gen_2d, disc_2d)
    # print(linear_cca.score(gen_2d, disc_2d))

    # # Calculate canonical correlations
    # canonical_correlations = [np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1] for i in range(n_components)]
    # print(f"Canonical Correlations: {canonical_correlations}")

    # sns.heatmap(linear_cca.x_loadings_, annot=True, cmap='coolwarm')
    # plt.title("Canonical Loadings for Generator")
    # plt.savefig("generator_canonical_loadings.png")
    # plt.close()

    # sns.heatmap(linear_cca.y_loadings_, annot=True, cmap='coolwarm')
    # plt.title("Canonical Loadings for Discriminator")
    # plt.savefig("discriminator_canonical_loadings.png")
    # plt.close()
    
    # Alternative: Layer-wise CCA analysis
    layer_scores = []
    canonical_correlations = []
    if args.layer_wise:
        print("\nRunning layer-wise CCA analysis...")
        layer_correlations = []
        
        num_layers = gen_activations.shape[1]
        for layer_idx in range(num_layers):
            # Extract activations for this layer only
            gen_layer = gen_activations[:, layer_idx, :]  # (num_samples, hidden_dim)
            disc_layer = disc_activations[:, layer_idx, :]  # (num_samples, hidden_dim)
            
            # Option 1: Use PCA preprocessing for better CCA results
            if args.use_pca:
                from sklearn.decomposition import PCA
                # Use PCA to reduce dimensionality while preserving most variance
                n_pca_components = min(gen_layer.shape[0] - 1, gen_layer.shape[1], 100)  # Keep more components
                pca_gen = PCA(n_components=n_pca_components)
                pca_disc = PCA(n_components=n_pca_components)
                
                gen_layer_reduced = pca_gen.fit_transform(gen_layer)
                disc_layer_reduced = pca_disc.fit_transform(disc_layer)
                
                print(f"Layer {layer_idx}: PCA reduced from {gen_layer.shape[1]} to {gen_layer_reduced.shape[1]} features")
                print(f"  PCA explained variance (gen): {pca_gen.explained_variance_ratio_.sum():.3f}")
                print(f"  PCA explained variance (disc): {pca_disc.explained_variance_ratio_.sum():.3f}")
                
                # Use all PCA components for CCA
                n_components = gen_layer_reduced.shape[1]
                gen_layer = gen_layer_reduced
                disc_layer = disc_layer_reduced
            else:
                # Option 2: Use all features directly (may be slow/memory intensive)
                max_components = min(disc_layer.shape[0], gen_layer.shape[1])  # Cap at 50 for computational efficiency
                n_components = max_components
                print(f"Layer {layer_idx}: Using {n_components} canonical components (from {gen_layer.shape[1]} features)")

            # Run CCA for this layer
            layer_cca = CCA(n_components=n_components, max_iter=5000)
            layer_cca.fit(gen_layer, disc_layer)
            
            X_c, Y_c = layer_cca.transform(gen_layer, disc_layer)
            
            # Calculate canonical correlations (the actual correlations we want)
            canonical_corrs = [np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1] for i in range(n_components)]
            
            # Calculate variance explained by each canonical component
            # Variance explained = canonical_correlation^2
            variance_explained = [corr**2 for corr in canonical_corrs]
            
            # Store the first canonical correlation (most important)
            first_canonical_corr = canonical_corrs[0] if len(canonical_corrs) > 0 else 0.0
            layer_scores.append(first_canonical_corr)
            
            # Store all canonical correlations for this layer
            canonical_correlations.append(canonical_corrs)
            
            # Print detailed results for this layer
            print(f"Layer {layer_idx}:")
            print(f"  First canonical correlation: {first_canonical_corr:.4f}")
            print(f"  Variance explained by first component: {variance_explained[0]:.4f}")
            # if len(canonical_corrs) > 1:
            #     print(f"  All canonical correlations: {[f'{c:.4f}' for c in canonical_corrs]}")
            #     print(f"  Total variance explained: {sum(variance_explained):.4f}")
            print()

            # print(f"Layer {layer_idx}: Canonical Correlations: {canonical_correlations}")

            # sns.heatmap(layer_cca.x_loadings_, annot=True, cmap='coolwarm')
            # plt.title("Canonical Loadings for Generator")
            # plt.savefig("generator_canonical_loadings.png")
            # plt.close()

            # sns.heatmap(layer_cca.y_loadings_, annot=True, cmap='coolwarm')
            # plt.title("Canonical Loadings for Discriminator")
            # plt.savefig("discriminator_canonical_loadings.png")
            # plt.close()
        
        # Save layer-wise results
        layer_scores = np.array(layer_scores)
        layer_correlations = np.array(layer_correlations)
        
        # Save as numpy arrays (.npy files)
        np.save(os.path.join(args.output_dir, "layer_wise_cca_scores.npy"), layer_scores)
        np.save(os.path.join(args.output_dir, "layer_wise_cca_correlations.npy"), layer_correlations)
        
        # Also save as JSON for easier reading
        import json
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Calculate variance explained for each layer
        variance_explained = []
        for layer_corrs in canonical_correlations:
            if len(layer_corrs) > 0:
                # Variance explained = sum of squared canonical correlations
                var_exp = sum([corr**2 for corr in layer_corrs])
                variance_explained.append(var_exp)
            else:
                variance_explained.append(0.0)
        
        results = {
            "layer_scores": layer_scores.tolist(),
            "layer_correlations": canonical_correlations,
            "variance_explained": variance_explained,
            "num_layers": len(layer_scores),
            "mean_correlation": float(np.mean(layer_scores)),
            "max_correlation": float(np.max(layer_scores)),
            "min_correlation": float(np.min(layer_scores)),
            "mean_variance_explained": float(np.mean(variance_explained)),
            "max_variance_explained": float(np.max(variance_explained)),
            "min_variance_explained": float(np.min(variance_explained))
        }
        
        with open(os.path.join(args.output_dir, "cca_results.json"), 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Saved layer-wise CCA scores to {args.output_dir}/layer_wise_cca_scores.npy")
        print(f"Saved layer-wise CCA correlations to {args.output_dir}/layer_wise_cca_correlations.npy")
        print(f"Saved summary to {args.output_dir}/cca_results.json")
        
        # Print summary
        print(f"\n📊 SUMMARY:")
        print(f"   • Total layers analyzed: {len(layer_scores)}")
        print(f"   • Mean canonical correlation: {np.mean(layer_scores):.4f}")
        print(f"   • Max canonical correlation: {np.max(layer_scores):.4f}")
        print(f"   • Min canonical correlation: {np.min(layer_scores):.4f}")
        
        # Find layers with highest/lowest correlations
        max_idx = np.argmax(layer_scores)
        min_idx = np.argmin(layer_scores)
        print(f"   • Highest correlation: Layer {max_idx} ({layer_scores[max_idx]:.4f})")
        print(f"   • Lowest correlation: Layer {min_idx} ({layer_scores[min_idx]:.4f})")
        
        # Count layers by correlation strength
        high_corr = np.sum(np.array(layer_scores) > 0.8)
        med_corr = np.sum((np.array(layer_scores) > 0.5) & (np.array(layer_scores) <= 0.8))
        low_corr = np.sum(np.array(layer_scores) <= 0.5)
        
        print(f"   • High correlation (>0.8): {high_corr} layers")
        print(f"   • Medium correlation (0.5-0.8): {med_corr} layers") 
        print(f"   • Low correlation (≤0.5): {low_corr} layers")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CCA analysis on activation arrays")
    parser.add_argument("--gen_activations", type=str, required=True, help="generator activations .npy file")
    parser.add_argument("--disc_activations", type=str, required=True, help="discriminator activations .npy file")
    parser.add_argument("--output_dir", type=str, default='outputs/cca', help="output directory")
    parser.add_argument("--layer_wise", action="store_true", help="run layer-wise CCA analysis in addition to full CCA")
    parser.add_argument("--use_pca", action="store_true", help="use PCA preprocessing to reduce dimensionality before CCA")

    args = parser.parse_args()
    main(args)