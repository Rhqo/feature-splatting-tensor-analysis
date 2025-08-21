import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from PIL import Image
import os
from tqdm import tqdm


# 'dinov2' or 'samclip'
MODEL = 'samclip'

file_path = '/home/kbh/Desktop/git/nvs/outputs/smartfarm_tomato/feature-splatting/2025-08-20_110803/feature_splatting_samclip_features.pt'
image_path_prefix = '/home/kbh/Desktop/git/nvs'

output_dir = f'{MODEL}_visualizations'
os.makedirs(output_dir, exist_ok=True)

data = torch.load(file_path, map_location=torch.device('cpu'), weights_only=False)

image_fnames = data.get('image_fnames')
feature_dict = data.get('feature_dict')

tensor = feature_dict.get(MODEL)
numpy = tensor.numpy()



for img_idx in tqdm(range(len(image_fnames)), desc="Generating visualizations"):
    features = numpy[img_idx]
    features_transposed = np.transpose(features, (1, 2, 0))
    h, w, c = features_transposed.shape

    features_reshaped = features_transposed.reshape(h * w, c)
    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(features_reshaped)

    pca_result_reshaped = pca_result.reshape(h, w, 3)
    pca_img = (pca_result_reshaped - pca_result_reshaped.min()) / (pca_result_reshaped.max() - pca_result_reshaped.min())

    image_path = image_fnames[img_idx]
    original_image_path = os.path.join(image_path_prefix, image_path)
    original_image = Image.open(original_image_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(original_image)
    axes[0].set_title(f"Original Image: {os.path.basename(original_image_path)}")
    axes[0].axis('off')

    axes[1].imshow(pca_img)
    axes[1].set_title(f"{MODEL} Feature Map (PCA)")
    axes[1].axis('off')

    plt.tight_layout()
    output_filename = os.path.join(output_dir, f'{MODEL}_visualization_{img_idx:04d}.png')
    plt.savefig(output_filename)
    plt.close(fig)

print(f"All visualizations saved to {output_dir}")