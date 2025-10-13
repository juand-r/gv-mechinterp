import numpy as np
# from cca_zoo.linear import CCA
from sklearn.cross_decomposition import CCA
import argparse
import matplotlib.pyplot as plt
import seaborn as sns

def main(args):
    # Load 3D activation arrays
    gen_activations = np.load(args.gen_activations)
    disc_activations = np.load(args.disc_activations)
    
    print(f"Original generator activations shape: {gen_activations.shape}")
    print(f"Original discriminator activations shape: {disc_activations.shape}")
    
    # Reshape 3D arrays to 2D for CCA
    # From (num_samples, num_layers, hidden_dim) to (num_samples, num_layers * hidden_dim)
    num_samples, num_layers, hidden_dim = gen_activations.shape
    
    gen_2d = gen_activations.reshape(num_samples, -1)
    disc_2d = disc_activations.reshape(num_samples, -1)


    print(f"Reshaped generator activations shape: {gen_2d.shape}")
    print(f"Reshaped discriminator activations shape: {disc_2d.shape}")
    
    n_components = min(gen_2d.shape[0], disc_2d.shape[0])
    # Run CCA on 2D arrays
    linear_cca = CCA(n_components=n_components)
    linear_cca.fit(gen_2d, disc_2d)

    X_c, Y_c = linear_cca.transform(gen_2d, disc_2d)
    print(linear_cca.score(gen_2d, disc_2d))

    # Calculate canonical correlations
    canonical_correlations = [np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1] for i in range(n_components)]
    print(f"Canonical Correlations: {canonical_correlations}")

    sns.heatmap(linear_cca.x_loadings_, annot=True, cmap='coolwarm')
    plt.title("Canonical Loadings for Generator")
    plt.savefig("generator_canonical_loadings.png")
    plt.close()

    sns.heatmap(linear_cca.y_loadings_, annot=True, cmap='coolwarm')
    plt.title("Canonical Loadings for Discriminator")
    plt.savefig("discriminator_canonical_loadings.png")
    plt.close()
    
    # # Save results
    # import os
    # os.makedirs(args.output_dir, exist_ok=True)
    
    # np.save(os.path.join(args.output_dir, "cca_correlations.npy"), linear_cca.cca_correlations)
    # print(f"Saved CCA correlations to {args.output_dir}/cca_correlations.npy")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CCA analysis on activation arrays")
    parser.add_argument("--gen_activations", type=str, required=True, help="generator activations .npy file")
    parser.add_argument("--disc_activations", type=str, required=True, help="discriminator activations .npy file")
    parser.add_argument("--output_dir", type=str, default='outputs/cca', help="output directory")
    parser.add_argument("--layer_wise", action="store_true", help="run layer-wise CCA analysis in addition to full CCA")

    args = parser.parse_args()
    main(args)