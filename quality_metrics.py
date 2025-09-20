"""
Quality Assessment Metrics Module
Implementation of various non-reference image quality assessment metrics
for evaluating preprocessing techniques on Arabic handwritten documents.
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.stats import entropy
from skimage import feature, filters, measure
from skimage.metrics import structural_similarity as ssim
import math
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class QualityMetrics:
    """Collection of non-reference image quality assessment metrics."""
    
    @staticmethod
    def brisque_score(image: np.ndarray) -> float:
        """
        Calculate BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator) score.
        Lower scores indicate better quality.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Normalize to [0, 1]
        gray = gray.astype(np.float64) / 255.0
        
        # Calculate local mean
        mu = cv2.GaussianBlur(gray, (11, 11), 1.166)
        
        # Calculate local variance
        mu_sq = mu * mu
        sigma = cv2.GaussianBlur(gray * gray, (11, 11), 1.166)
        sigma = np.sqrt(np.abs(sigma - mu_sq))
        
        # Normalize
        structdis = (gray - mu) / (sigma + 1e-10)
        
        # Calculate features (simplified version)
        # In practice, BRISQUE uses more sophisticated feature extraction
        features = []
        
        # Mean and variance of normalized image
        features.extend([np.mean(structdis), np.var(structdis)])
        
        # Skewness and kurtosis
        mean_val = np.mean(structdis)
        std_val = np.std(structdis)
        if std_val > 0:
            skewness = np.mean(((structdis - mean_val) / std_val) ** 3)
            kurtosis = np.mean(((structdis - mean_val) / std_val) ** 4) - 3
        else:
            skewness = kurtosis = 0
        
        features.extend([skewness, kurtosis])
        
        # Simple BRISQUE approximation (in practice, this requires training)
        brisque_score = np.mean(np.abs(features)) * 100
        
        return brisque_score
    
    @staticmethod
    def niqe_score(image: np.ndarray) -> float:
        """
        Calculate NIQE (Natural Image Quality Evaluator) score.
        Lower scores indicate better quality.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Normalize to [0, 1]
        gray = gray.astype(np.float64) / 255.0
        
        # Calculate local patches
        patch_size = 6
        patches = []
        
        for i in range(0, gray.shape[0] - patch_size + 1, patch_size):
            for j in range(0, gray.shape[1] - patch_size + 1, patch_size):
                patch = gray[i:i+patch_size, j:j+patch_size]
                patches.append(patch.flatten())
        
        if not patches:
            return float('inf')
        
        patches = np.array(patches)
        
        # Calculate mean and covariance
        mean_patch = np.mean(patches, axis=0)
        cov_patch = np.cov(patches.T)
        
        # Simple NIQE approximation
        eigenvals = np.linalg.eigvals(cov_patch + 1e-10 * np.eye(cov_patch.shape[0]))
        niqe_score = np.sum(np.log(eigenvals + 1e-10))
        
        return abs(niqe_score)
    
    @staticmethod
    def piqe_score(image: np.ndarray) -> float:
        """
        Calculate PIQE (Perception-based Image Quality Evaluator) score.
        Lower scores indicate better quality.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Calculate spatial activity
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        spatial_activity = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Calculate distortion measure
        mean_activity = np.mean(spatial_activity)
        std_activity = np.std(spatial_activity)
        
        # PIQE score approximation
        piqe_score = std_activity / (mean_activity + 1e-10)
        
        return piqe_score * 100
    
    @staticmethod
    def laplacian_variance(image: np.ndarray) -> float:
        """
        Calculate Laplacian variance as a measure of image sharpness.
        Higher values indicate sharper images.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Calculate Laplacian
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Return variance
        return laplacian.var()
    
    @staticmethod
    def gradient_magnitude_variance(image: np.ndarray) -> float:
        """
        Calculate gradient magnitude variance as a sharpness measure.
        Higher values indicate sharper images.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Calculate gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Calculate gradient magnitude
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        return grad_magnitude.var()
    
    @staticmethod
    def entropy_measure(image: np.ndarray) -> float:
        """
        Calculate image entropy as a measure of information content.
        Higher values indicate more information/detail.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Calculate histogram
        hist, _ = np.histogram(gray, bins=256, range=(0, 256))
        
        # Normalize histogram
        hist = hist / np.sum(hist)
        
        # Remove zero entries
        hist = hist[hist > 0]
        
        # Calculate entropy
        return entropy(hist, base=2)
    
    @staticmethod
    def contrast_measure(image: np.ndarray) -> float:
        """
        Calculate RMS contrast measure.
        Higher values indicate better contrast.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Normalize to [0, 1]
        gray = gray.astype(np.float64) / 255.0
        
        # Calculate mean
        mean_val = np.mean(gray)
        
        # Calculate RMS contrast
        rms_contrast = np.sqrt(np.mean((gray - mean_val)**2))
        
        return rms_contrast
    
    @staticmethod
    def snr_estimate(image: np.ndarray) -> float:
        """
        Estimate Signal-to-Noise Ratio.
        Higher values indicate better quality.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Estimate signal and noise
        # Signal: mean of the image
        signal = np.mean(gray)
        
        # Noise: standard deviation of Laplacian (high-frequency content)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        noise = np.std(laplacian)
        
        # Calculate SNR
        if noise > 0:
            snr = 20 * np.log10(signal / noise)
        else:
            snr = float('inf')
        
        return snr
    
    @staticmethod
    def edge_density(image: np.ndarray) -> float:
        """
        Calculate edge density as a measure of detail preservation.
        Higher values indicate more preserved edges/details.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Calculate edge density
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        return edge_density
    
    @staticmethod
    def local_binary_pattern_uniformity(image: np.ndarray) -> float:
        """
        Calculate Local Binary Pattern uniformity measure.
        Higher values indicate better texture preservation.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Calculate LBP
        radius = 3
        n_points = 8 * radius
        lbp = feature.local_binary_pattern(gray, n_points, radius, method='uniform')
        
        # Calculate uniformity (inverse of variance)
        uniformity = 1.0 / (np.var(lbp) + 1e-10)
        
        return uniformity


class QualityAssessment:
    """Main class for comprehensive quality assessment."""
    
    def __init__(self):
        self.metrics = {
            'brisque': QualityMetrics.brisque_score,
            'niqe': QualityMetrics.niqe_score,
            'piqe': QualityMetrics.piqe_score,
            'laplacian_var': QualityMetrics.laplacian_variance,
            'gradient_var': QualityMetrics.gradient_magnitude_variance,
            'entropy': QualityMetrics.entropy_measure,
            'contrast': QualityMetrics.contrast_measure,
            'snr': QualityMetrics.snr_estimate,
            'edge_density': QualityMetrics.edge_density,
            'lbp_uniformity': QualityMetrics.local_binary_pattern_uniformity,
        }
    
    def evaluate_image(self, image: np.ndarray) -> Dict[str, float]:
        """Evaluate image using all available quality metrics."""
        results = {}
        
        for metric_name, metric_func in self.metrics.items():
            try:
                score = metric_func(image)
                results[metric_name] = score
                logger.debug(f"{metric_name}: {score:.4f}")
            except Exception as e:
                logger.warning(f"Error calculating {metric_name}: {str(e)}")
                results[metric_name] = float('nan')
        
        return results
    
    def get_available_metrics(self) -> list:
        """Get list of available quality metrics."""
        return list(self.metrics.keys())
    
    def compare_images(self, original: np.ndarray, processed: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Compare original and processed images using all metrics."""
        original_scores = self.evaluate_image(original)
        processed_scores = self.evaluate_image(processed)
        
        return {
            'original': original_scores,
            'processed': processed_scores,
            'improvement': {
                metric: processed_scores[metric] - original_scores[metric]
                for metric in original_scores.keys()
                if not (np.isnan(original_scores[metric]) or np.isnan(processed_scores[metric]))
            }
        }


if __name__ == "__main__":
    # Example usage
    qa = QualityAssessment()
    print("Available quality metrics:")
    for metric in qa.get_available_metrics():
        print(f"  - {metric}")
