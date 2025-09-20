"""
Demo script to test the Arabic handwritten text preprocessing framework.
This script demonstrates basic functionality without running the full evaluation.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Import our framework modules
from preprocessing_framework import PreprocessingFramework
from quality_metrics import QualityAssessment


def demo_single_image():
    """Demonstrate preprocessing and quality assessment on a single image."""
    
    # Initialize framework
    preprocessing = PreprocessingFramework()
    quality_assessment = QualityAssessment()
    
    # Find a sample image
    samples_dir = Path("samples")
    if not samples_dir.exists():
        print("Error: samples directory not found!")
        return
    
    # Find the first available image
    sample_image = None
    for book_folder in samples_dir.iterdir():
        if book_folder.is_dir():
            for image_file in book_folder.glob("*.tif"):
                sample_image = image_file
                break
        if sample_image:
            break
    
    if not sample_image:
        print("Error: No sample images found!")
        return
    
    print(f"Using sample image: {sample_image}")
    
    # Load the image
    try:
        original_image = preprocessing.load_image(str(sample_image))
        print(f"Loaded image with shape: {original_image.shape}")
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    # Test a few preprocessing techniques
    techniques_to_test = ['original', 'gaussian_blur', 'clahe', 'bilateral_filter']
    
    print(f"\nTesting preprocessing techniques:")
    print("-" * 50)
    
    results = {}
    
    for technique in techniques_to_test:
        try:
            # Apply preprocessing
            if technique == 'original':
                processed_image = preprocessing.apply_technique(original_image, technique)
            else:
                processed_image = preprocessing.apply_technique(original_image, technique)
            
            # Evaluate quality
            quality_scores = quality_assessment.evaluate_image(processed_image)
            
            # Store results
            results[technique] = {
                'image': processed_image,
                'scores': quality_scores
            }
            
            print(f"{technique:20} - BRISQUE: {quality_scores.get('brisque', 'N/A'):>8.3f}, "
                  f"Laplacian Var: {quality_scores.get('laplacian_var', 'N/A'):>10.1f}, "
                  f"Entropy: {quality_scores.get('entropy', 'N/A'):>6.3f}")
            
        except Exception as e:
            print(f"{technique:20} - Error: {str(e)}")
    
    # Create a simple visualization
    if len(results) > 1:
        print(f"\nCreating visualization...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for idx, (technique, data) in enumerate(results.items()):
            if idx < 4:  # Only show first 4 techniques
                # Convert BGR to RGB for matplotlib
                if len(data['image'].shape) == 3:
                    display_image = cv2.cvtColor(data['image'], cv2.COLOR_BGR2RGB)
                else:
                    display_image = data['image']
                
                axes[idx].imshow(display_image, cmap='gray' if len(display_image.shape) == 2 else None)
                axes[idx].set_title(f"{technique}\nBRISQUE: {data['scores'].get('brisque', 0):.2f}")
                axes[idx].axis('off')
        
        plt.tight_layout()
        
        # Save the plot
        output_path = Path("demo_results.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {output_path}")
        plt.close()
    
    print(f"\nDemo completed successfully!")


def list_available_components():
    """List all available preprocessing techniques and quality metrics."""
    
    preprocessing = PreprocessingFramework()
    quality_assessment = QualityAssessment()
    
    print("Available Preprocessing Techniques:")
    print("-" * 40)
    for technique in preprocessing.get_available_techniques():
        print(f"  - {technique}")
    
    print(f"\nAvailable Quality Metrics:")
    print("-" * 40)
    for metric in quality_assessment.get_available_metrics():
        print(f"  - {metric}")


def main():
    """Main demo function."""
    
    print("Arabic Handwritten Text Preprocessing Framework - Demo")
    print("=" * 60)
    
    # List available components
    list_available_components()
    
    print(f"\n" + "=" * 60)
    
    # Run single image demo
    demo_single_image()


if __name__ == "__main__":
    main()
