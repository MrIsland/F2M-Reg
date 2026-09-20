import torch
import numpy as np

def get_encoder(encoding, input_dim=3, degree=4, n_bins=16, n_frequencies=12, n_levels=16, level_dim=2, base_resolution=16, log2_hashmap_size=19, desired_resolution=512):
    import tinycudann as tcnn
    if 'dense' in encoding.lower():
        n_levels = 4
        per_level_scale = np.exp2(np.log2(desired_resolution / n_levels) / (n_levels - 1))
        embed = tcnn.Encoding(n_input_dims=input_dim, encoding_config={'otype': 'Grid', 'type': 'Dense', 'n_levels': n_levels, 'n_features_per_level': level_dim, 'base_resolution': base_resolution, 'per_level_scale': per_level_scale, 'interpolation': 'Linear'}, dtype=torch.float)
        out_dim = embed.n_output_dims
    elif 'hash' in encoding.lower() or 'tiled' in encoding.lower():
        print('Hash size', log2_hashmap_size)
        per_level_scale = np.exp2(np.log2(desired_resolution / base_resolution) / (n_levels - 1))
        embed = tcnn.Encoding(n_input_dims=input_dim, encoding_config={'otype': 'HashGrid', 'n_levels': n_levels, 'n_features_per_level': level_dim, 'log2_hashmap_size': log2_hashmap_size, 'base_resolution': base_resolution, 'per_level_scale': per_level_scale}, dtype=torch.float)
        out_dim = embed.n_output_dims
    elif 'spherical' in encoding.lower():
        embed = tcnn.Encoding(n_input_dims=input_dim, encoding_config={'otype': 'SphericalHarmonics', 'degree': degree}, dtype=torch.float)
        out_dim = embed.n_output_dims
    elif 'blob' in encoding.lower():
        print('Use blob')
        embed = tcnn.Encoding(n_input_dims=input_dim, encoding_config={'otype': 'OneBlob', 'n_bins': n_bins}, dtype=torch.float)
        out_dim = embed.n_output_dims
    elif 'freq' in encoding.lower():
        print('Use frequency')
        embed = tcnn.Encoding(n_input_dims=input_dim, encoding_config={'otype': 'Frequency', 'n_frequencies': n_frequencies}, dtype=torch.float)
        out_dim = embed.n_output_dims
    elif 'identity' in encoding.lower():
        embed = tcnn.Encoding(n_input_dims=input_dim, encoding_config={'otype': 'Identity'}, dtype=torch.float)
        out_dim = embed.n_output_dims
    return (embed, out_dim)
