import torch
import numpy as np
import os

# .pt 파일 경로
file_path = '/home/kbh/Desktop/git/nvs/outputs/smartfarm_tomato/feature-splatting/2025-08-20_110803/feature_splatting_samclip_features.pt'

data = torch.load(file_path, map_location=torch.device('cpu'), weights_only=False)
# args, image_frames, feature_dict
image_fnames = data.get('image_fnames')
feature_dict = data.get('feature_dict')


samclip_tensor = feature_dict.get('samclip')
dinov2_tensor = feature_dict.get('dinov2')

samclip_numpy = samclip_tensor.numpy()
dinov2_numpy = dinov2_tensor.numpy()


print(samclip_numpy.shape)
print(dinov2_numpy.shape)