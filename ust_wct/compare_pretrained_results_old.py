

import matplotlib.pyplot as plt
from PIL import Image
import os

def compare_results():
    
    content = Image.open('content/golden_gate.jpg')
    style = Image.open('style/style.png')
    
    results = []
    labels = ['Content', 'Style']
    results.append(content)
    results.append(style)
    
    for alpha in [0.3, 0.6, 1.0]:
        path = f'outputs/ref_alpha_{alpha}.jpg'
        if os.path.exists(path):
            results.append(Image.open(path))
            labels.append(f'α={alpha}')
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (img, label) in enumerate(zip(results, labels)):
        axes[i].imshow(img)
        axes[i].set_title(label, fontsize=14, fontweight='bold')
        axes[i].axis('off')
    
    for i in range(len(results), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Universal Style Transfer with Pretrained Models (pietrocarbo/deep-transfer)', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/pretrained_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    compare_results()
