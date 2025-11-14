
import matplotlib.pyplot as plt
from PIL import Image
import os

def create_comparison_grid():
    
    contents = ['in1', 'in4', 'face']
    styles = ['brick', 'cubism', 'in1']
    
    fig, axes = plt.subplots(len(contents), len(styles) + 2, figsize=(20, 12))
    
    for i, content in enumerate(contents):
        content_img = Image.open(f'deep-transfer/inputs/contents/{content}.jpg')
        axes[i, 0].imshow(content_img)
        if i == 0:
            axes[i, 0].set_title('Content', fontsize=14, fontweight='bold')
        axes[i, 0].set_ylabel(f'{content}', fontsize=12, fontweight='bold')
        axes[i, 0].axis('off')
        
        for j, style in enumerate(styles):
            if i == 0:
                style_img = Image.open(f'deep-transfer/inputs/styles/{style}.jpg')
                axes[i, j + 1].imshow(style_img)
                axes[i, j + 1].set_title(f'Style: {style}', fontsize=14, fontweight='bold')
            else:
                result_path = f'outputs/my_{content}_{style}.jpg'
                if os.path.exists(result_path):
                    result_img = Image.open(result_path)
                    axes[i, j + 1].imshow(result_img)
                else:
                    axes[i, j + 1].text(0.5, 0.5, 'Not found', ha='center', va='center')
            axes[i, j + 1].axis('off')
        
        if i > 0:
            result_path = f'outputs/my_{content}_brick.jpg'
            if os.path.exists(result_path):
                result_img = Image.open(result_path)
                axes[i, -1].imshow(result_img)
                axes[i, -1].set_title('brick result', fontsize=10)
        else:
            axes[i, -1].axis('off')
        axes[i, -1].axis('off')
    
    for j, style in enumerate(styles):
        result_path = f'outputs/my_in1_{style}.jpg'
        if os.path.exists(result_path):
            result_img = Image.open(result_path)
            axes[0, j + 1].imshow(result_img)
    
    plt.suptitle('Style Transfer Results - Our Trained Decoder (decoder_r41_complex)', 
                 fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('outputs/my_decoder_comparison_grid.png', dpi=150, bbox_inches='tight')
    plt.close()


def create_simple_grid():
    
    combinations = [
        ('in1', 'brick'), ('in1', 'cubism'), ('in1', 'in1'),
        ('in4', 'brick'), ('in4', 'cubism'), ('in4', 'in1'),
        ('face', 'brick'), ('face', 'cubism'), ('face', 'in1'),
    ]
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    for idx, (content, style) in enumerate(combinations):
        row = idx // 3
        col = (idx % 3) + 1
        
        if col == 1:
            content_img = Image.open(f'deep-transfer/inputs/contents/{content}.jpg')
            axes[row, 0].imshow(content_img)
            axes[row, 0].set_title(f'Content: {content}', fontsize=12, fontweight='bold')
            axes[row, 0].axis('off')
        
        result_path = f'outputs/my_{content}_{style}.jpg'
        if os.path.exists(result_path):
            result_img = Image.open(result_path)
            axes[row, col].imshow(result_img)
            axes[row, col].set_title(f'Style: {style}', fontsize=11)
        axes[row, col].axis('off')
    
    plt.suptitle('Style Transfer with Our Trained Decoder (α=0.6)', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/my_decoder_simple_grid.png', dpi=150, bbox_inches='tight')
    print(" Simple grid saved to: outputs/my_decoder_simple_grid.png")
    plt.close()


if __name__ == "__main__":
    create_simple_grid()
