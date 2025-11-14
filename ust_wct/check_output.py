import torch
from PIL import Image
import torchvision.transforms as T

img = Image.open('outputs/test_no_norm.jpg')
print(f"Output image size: {img.size}")
print(f"Output image mode: {img.mode}")

tensor = T.ToTensor()(img)

if tensor.max() < 0.1:
    print(" Output is mostly BLACK")
elif tensor.min() > 0.9:
    print(" Output is mostly WHITE")
elif tensor.std() < 0.05:
    print(" Output has very LOW variance (flat/gray)")
else:
    print(" Output has reasonable range")
