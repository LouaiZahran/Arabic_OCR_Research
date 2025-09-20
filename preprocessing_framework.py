"""
Arabic Handwritten Text Preprocessing Framework
A minimal framework for testing different preprocessing techniques on Arabic handwritten documents
with quality assessment using various non-reference image quality metrics.
"""

import cv2
import numpy as np
from scipy import ndimage
from skimage import filters, morphology, restoration, exposure
from skimage.util import random_noise
from PIL import Image, ImageEnhance, ImageFilter
import os
from typing import Dict, List, Tuple, Callable
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PreprocessingTechniques:
    """Collection of preprocessing techniques for Arabic handwritten text documents."""
    
    @staticmethod
    def original(image: np.ndarray) -> np.ndarray:
        """Return original image without any preprocessing."""
        return image.copy()
    
    @staticmethod
    def gaussian_blur(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """Apply Gaussian blur to reduce noise."""
        return cv2.GaussianBlur(image, (0, 0), sigma)
    
    @staticmethod
    def median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply median filter to remove salt-and-pepper noise."""
        return cv2.medianBlur(image, kernel_size)
    
    @staticmethod
    def bilateral_filter(image: np.ndarray, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
        """Apply bilateral filter to preserve edges while reducing noise."""
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    @staticmethod
    def non_local_means_denoising(image: np.ndarray, h: float = 10, template_window_size: int = 7, search_window_size: int = 21) -> np.ndarray:
        """Apply Non-local Means Denoising."""
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, h, h, template_window_size, search_window_size)
        else:
            return cv2.fastNlMeansDenoising(image, None, h, template_window_size, search_window_size)
    
    @staticmethod
    def wiener_filter(image: np.ndarray, noise_variance: float = 0.01) -> np.ndarray:
        """Apply Wiener filter for deblurring."""
        # Convert to float
        img_float = image.astype(np.float64) / 255.0
        # Apply Wiener filter (simplified version)
        denoised = restoration.wiener(img_float, np.ones((5, 5)) / 25, noise_variance)
        return (np.clip(denoised, 0, 1) * 255).astype(np.uint8)
    
    @staticmethod
    def unsharp_masking(image: np.ndarray, radius: float = 1.0, amount: float = 1.0) -> np.ndarray:
        """Apply unsharp masking for edge enhancement."""
        img_float = image.astype(np.float64) / 255.0
        enhanced = restoration.unsharpen_mask(img_float, radius=radius, amount=amount)
        return (np.clip(enhanced, 0, 1) * 255).astype(np.uint8)
    
    @staticmethod
    def histogram_equalization(image: np.ndarray) -> np.ndarray:
        """Apply histogram equalization to improve contrast."""
        if len(image.shape) == 3:
            # Convert to YUV and equalize Y channel
            yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
            yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        else:
            return cv2.equalizeHist(image)
    
    @staticmethod
    def clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
        clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        if len(image.shape) == 3:
            # Convert to LAB and apply CLAHE to L channel
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:,:,0] = clahe_obj.apply(lab[:,:,0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            return clahe_obj.apply(image)
    
    @staticmethod
    def gamma_correction(image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
        """Apply gamma correction."""
        img_float = image.astype(np.float64) / 255.0
        corrected = np.power(img_float, gamma)
        return (corrected * 255).astype(np.uint8)
    
    @staticmethod
    def otsu_threshold(image: np.ndarray, blur_ksize: int = 5) -> np.ndarray:
        """Binarize image using Otsu's thresholding (optional pre-blur).
        Returns a single-channel binary image (uint8).
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Optional Gaussian blur to suppress noise before Otsu
        if blur_ksize is not None and blur_ksize > 1:
            # ensure kernel size is odd
            if blur_ksize % 2 == 0:
                blur_ksize += 1
            gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
        
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th
    
    @staticmethod
    def morphological_opening(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """Apply morphological opening to remove small noise."""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    
    @staticmethod
    def morphological_closing(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """Apply morphological closing to fill small gaps."""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    
    @staticmethod
    def edge_preserving_filter(image: np.ndarray, flags: int = 1, sigma_s: float = 50, sigma_r: float = 0.4) -> np.ndarray:
        """Apply edge-preserving filter."""
        return cv2.edgePreservingFilter(image, flags=flags, sigma_s=sigma_s, sigma_r=sigma_r)
    
    @staticmethod
    def anisotropic_diffusion(image: np.ndarray, num_iter: int = 15, delta_t: float = 0.14, kappa: float = 20) -> np.ndarray:
        """Apply anisotropic diffusion filtering (Perona-Malik)."""
        img = image.astype(np.float64)
        
        for _ in range(num_iter):
            # Calculate gradients
            nabla_n = np.roll(img, -1, axis=0) - img  # North
            nabla_s = np.roll(img, 1, axis=0) - img   # South
            nabla_e = np.roll(img, -1, axis=1) - img  # East
            nabla_w = np.roll(img, 1, axis=1) - img   # West
            
            # Calculate diffusion coefficients
            c_n = np.exp(-(nabla_n/kappa)**2)
            c_s = np.exp(-(nabla_s/kappa)**2)
            c_e = np.exp(-(nabla_e/kappa)**2)
            c_w = np.exp(-(nabla_w/kappa)**2)
            
            # Update image
            img += delta_t * (c_n*nabla_n + c_s*nabla_s + c_e*nabla_e + c_w*nabla_w)
        
        return np.clip(img, 0, 255).astype(np.uint8)


class PreprocessingFramework:
    """Main framework class for managing preprocessing techniques and evaluation."""
    
    def __init__(self):
        self.techniques = {
            'original': PreprocessingTechniques.original,
            'gaussian_blur': PreprocessingTechniques.gaussian_blur,
            'median_filter': PreprocessingTechniques.median_filter,
            'bilateral_filter': PreprocessingTechniques.bilateral_filter,
            'nlm_denoising': PreprocessingTechniques.non_local_means_denoising,
            'wiener_filter': PreprocessingTechniques.wiener_filter,
            'unsharp_masking': PreprocessingTechniques.unsharp_masking,
            'histogram_eq': PreprocessingTechniques.histogram_equalization,
            'clahe': PreprocessingTechniques.clahe,
            'gamma_correction': PreprocessingTechniques.gamma_correction,
            'otsu_threshold': PreprocessingTechniques.otsu_threshold,
            'morph_opening': PreprocessingTechniques.morphological_opening,
            'morph_closing': PreprocessingTechniques.morphological_closing,
            'edge_preserving': PreprocessingTechniques.edge_preserving_filter,
            'anisotropic_diffusion': PreprocessingTechniques.anisotropic_diffusion,
        }
        
    def load_image(self, image_path: str) -> np.ndarray:
        """Load image from file path."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            return image
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {str(e)}")
            raise
    
    def apply_technique(self, image: np.ndarray, technique_name: str, **kwargs) -> np.ndarray:
        """Apply a specific preprocessing technique to an image."""
        if technique_name not in self.techniques:
            raise ValueError(f"Unknown technique: {technique_name}")
        
        try:
            return self.techniques[technique_name](image, **kwargs)
        except Exception as e:
            logger.error(f"Error applying technique {technique_name}: {str(e)}")
            raise
    
    def get_available_techniques(self) -> List[str]:
        """Get list of available preprocessing techniques."""
        return list(self.techniques.keys())
    
    def save_image(self, image: np.ndarray, output_path: str) -> None:
        """Save processed image to file."""
        try:
            cv2.imwrite(output_path, image)
            logger.info(f"Saved processed image to {output_path}")
        except Exception as e:
            logger.error(f"Error saving image to {output_path}: {str(e)}")
            raise


if __name__ == "__main__":
    # Example usage
    framework = PreprocessingFramework()
    print("Available preprocessing techniques:")
    for technique in framework.get_available_techniques():
        print(f"  - {technique}")
