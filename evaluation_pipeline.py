"""
Evaluation Pipeline for Arabic Handwritten Text Preprocessing
Main script for running comprehensive evaluation of preprocessing techniques
on Arabic handwritten documents using various quality metrics.
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import json
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional

from preprocessing_framework import PreprocessingFramework
from quality_metrics import QualityAssessment

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('evaluation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """Main evaluation pipeline for preprocessing techniques assessment."""
    
    def __init__(self, samples_dir: str, output_dir: str = "results"):
        """
        Initialize the evaluation pipeline.
        
        Args:
            samples_dir: Path to the samples directory
            output_dir: Path to save results
        """
        self.samples_dir = Path(samples_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize framework and quality assessment
        self.preprocessing = PreprocessingFramework()
        self.quality_assessment = QualityAssessment()
        
        # Results storage
        self.results = []
        self.summary_stats = {}
        
        logger.info(f"Initialized evaluation pipeline")
        logger.info(f"Samples directory: {self.samples_dir}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def discover_images(self) -> List[Path]:
        """Discover all image files in the samples directory."""
        image_extensions = {'.tif', '.tiff', '.jpg', '.jpeg', '.png', '.bmp'}
        image_files = []
        
        for root, dirs, files in os.walk(self.samples_dir):
            for file in files:
                if Path(file).suffix.lower() in image_extensions:
                    image_files.append(Path(root) / file)
        
        logger.info(f"Discovered {len(image_files)} image files")
        return sorted(image_files)
    
    def process_single_image(self, image_path: Path, technique_name: str, 
                           technique_params: Dict = None) -> Dict:
        """
        Process a single image with a specific technique and evaluate quality.
        
        Args:
            image_path: Path to the image file
            technique_name: Name of the preprocessing technique
            technique_params: Parameters for the technique
            
        Returns:
            Dictionary containing evaluation results
        """
        try:
            # Load original image
            original_image = self.preprocessing.load_image(str(image_path))
            
            # Apply preprocessing technique
            if technique_params is None:
                technique_params = {}
            
            processed_image = self.preprocessing.apply_technique(
                original_image, technique_name, **technique_params
            )
            
            # Evaluate quality
            comparison = self.quality_assessment.compare_images(original_image, processed_image)
            
            # Prepare result
            result = {
                'image_path': str(image_path.relative_to(self.samples_dir)),
                'book_folder': image_path.parent.name,
                'image_name': image_path.name,
                'technique': technique_name,
                'technique_params': technique_params,
                'timestamp': datetime.now().isoformat(),
            }
            
            # Add quality scores
            for metric_name in self.quality_assessment.get_available_metrics():
                result[f'original_{metric_name}'] = comparison['original'].get(metric_name, np.nan)
                result[f'processed_{metric_name}'] = comparison['processed'].get(metric_name, np.nan)
                result[f'improvement_{metric_name}'] = comparison['improvement'].get(metric_name, np.nan)
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing {image_path} with {technique_name}: {str(e)}")
            return None
    
    def run_comprehensive_evaluation(self, max_images_per_book: int = 5, 
                                   selected_techniques: List[str] = None) -> None:
        """
        Run comprehensive evaluation on all discovered images.
        
        Args:
            max_images_per_book: Maximum number of images to process per book folder
            selected_techniques: List of techniques to evaluate (None for all)
        """
        logger.info("Starting comprehensive evaluation...")
        
        # Discover images
        all_images = self.discover_images()
        
        # Group images by book folder
        images_by_book = {}
        for img_path in all_images:
            book_name = img_path.parent.name
            if book_name not in images_by_book:
                images_by_book[book_name] = []
            images_by_book[book_name].append(img_path)
        
        # Select subset of images per book
        selected_images = []
        for book_name, book_images in images_by_book.items():
            selected = book_images[:max_images_per_book]
            selected_images.extend(selected)
            logger.info(f"Selected {len(selected)} images from {book_name}")
        
        # Get techniques to evaluate
        if selected_techniques is None:
            techniques_to_test = self.preprocessing.get_available_techniques()
        else:
            techniques_to_test = selected_techniques
        
        logger.info(f"Testing {len(techniques_to_test)} techniques on {len(selected_images)} images")
        
        # Define technique parameters (you can customize these)
        technique_params = {
            'gaussian_blur': [{'sigma': 0.5}, {'sigma': 1.0}, {'sigma': 1.5}],
            'median_filter': [{'kernel_size': 3}, {'kernel_size': 5}, {'kernel_size': 7}],
            'bilateral_filter': [{'d': 5}, {'d': 9}, {'d': 13}],
            'gamma_correction': [{'gamma': 0.8}, {'gamma': 1.2}, {'gamma': 1.5}],
            'clahe': [{'clip_limit': 1.0}, {'clip_limit': 2.0}, {'clip_limit': 3.0}],
            'otsu_threshold': [{'blur_ksize': 3}, {'blur_ksize': 5}, {'blur_ksize': 7}, {'blur_ksize': None}],
        }
        
        # Process all combinations
        total_combinations = 0
        for technique in techniques_to_test:
            if technique in technique_params:
                total_combinations += len(technique_params[technique]) * len(selected_images)
            else:
                total_combinations += len(selected_images)
        
        progress_bar = tqdm(total=total_combinations, desc="Processing images")
        
        for image_path in selected_images:
            for technique in techniques_to_test:
                if technique in technique_params:
                    # Test multiple parameter combinations
                    for params in technique_params[technique]:
                        result = self.process_single_image(image_path, technique, params)
                        if result is not None:
                            self.results.append(result)
                        progress_bar.update(1)
                else:
                    # Test with default parameters
                    result = self.process_single_image(image_path, technique)
                    if result is not None:
                        self.results.append(result)
                    progress_bar.update(1)
        
        progress_bar.close()
        logger.info(f"Completed evaluation. Processed {len(self.results)} combinations")
    
    def save_results(self) -> None:
        """Save evaluation results to files."""
        if not self.results:
            logger.warning("No results to save")
            return
        
        # Save detailed results as CSV
        df = pd.DataFrame(self.results)
        csv_path = self.output_dir / f"detailed_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved detailed results to {csv_path}")
        
        # Save results as JSON
        json_path = self.output_dir / f"detailed_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Saved detailed results to {json_path}")
        
        # Calculate and save summary statistics
        self.calculate_summary_statistics()
        summary_path = self.output_dir / f"summary_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_path, 'w') as f:
            json.dump(self.summary_stats, f, indent=2, default=str)
        logger.info(f"Saved summary statistics to {summary_path}")
    
    def calculate_summary_statistics(self) -> None:
        """Calculate summary statistics for all techniques and metrics."""
        if not self.results:
            return
        
        df = pd.DataFrame(self.results)
        
        # Get metric columns
        improvement_cols = [col for col in df.columns if col.startswith('improvement_')]
        processed_cols = [col for col in df.columns if col.startswith('processed_')]
        
        # Calculate statistics by technique
        technique_stats = {}
        
        for technique in df['technique'].unique():
            technique_df = df[df['technique'] == technique]
            
            technique_stats[technique] = {
                'count': len(technique_df),
                'improvements': {},
                'processed_scores': {}
            }
            
            # Calculate improvement statistics
            for col in improvement_cols:
                metric_name = col.replace('improvement_', '')
                values = technique_df[col].dropna()
                if len(values) > 0:
                    technique_stats[technique]['improvements'][metric_name] = {
                        'mean': float(values.mean()),
                        'std': float(values.std()),
                        'median': float(values.median()),
                        'min': float(values.min()),
                        'max': float(values.max()),
                        'positive_improvements': int((values > 0).sum()),
                        'negative_improvements': int((values < 0).sum())
                    }
            
            # Calculate processed score statistics
            for col in processed_cols:
                metric_name = col.replace('processed_', '')
                values = technique_df[col].dropna()
                if len(values) > 0:
                    technique_stats[technique]['processed_scores'][metric_name] = {
                        'mean': float(values.mean()),
                        'std': float(values.std()),
                        'median': float(values.median()),
                        'min': float(values.min()),
                        'max': float(values.max())
                    }
        
        self.summary_stats = {
            'evaluation_info': {
                'total_combinations': len(self.results),
                'unique_techniques': len(df['technique'].unique()),
                'unique_images': len(df['image_path'].unique()),
                'evaluation_date': datetime.now().isoformat()
            },
            'technique_statistics': technique_stats
        }
    
    def generate_visualizations(self) -> None:
        """Generate visualization plots for the evaluation results."""
        if not self.results:
            logger.warning("No results to visualize")
            return
        
        df = pd.DataFrame(self.results)
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Improvement heatmap for each metric
        improvement_cols = [col for col in df.columns if col.startswith('improvement_')]
        
        if improvement_cols:
            # Create improvement matrix
            improvement_data = []
            techniques = df['technique'].unique()
            
            for technique in techniques:
                technique_df = df[df['technique'] == technique]
                row = []
                for col in improvement_cols:
                    metric_name = col.replace('improvement_', '')
                    mean_improvement = technique_df[col].mean()
                    row.append(mean_improvement)
                improvement_data.append(row)
            
            # Create heatmap
            plt.figure(figsize=(12, 8))
            metric_names = [col.replace('improvement_', '') for col in improvement_cols]
            
            improvement_matrix = np.array(improvement_data)
            
            # Handle NaN values
            improvement_matrix = np.nan_to_num(improvement_matrix, nan=0.0)
            
            sns.heatmap(improvement_matrix, 
                       xticklabels=metric_names,
                       yticklabels=techniques,
                       annot=True, 
                       fmt='.3f',
                       cmap='RdYlBu_r',
                       center=0)
            
            plt.title('Mean Quality Improvement by Technique and Metric')
            plt.xlabel('Quality Metrics')
            plt.ylabel('Preprocessing Techniques')
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            
            heatmap_path = self.output_dir / f"improvement_heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved improvement heatmap to {heatmap_path}")
        
        # 2. Box plots for key metrics
        key_metrics = ['brisque', 'laplacian_var', 'contrast', 'entropy']
        
        for metric in key_metrics:
            improvement_col = f'improvement_{metric}'
            if improvement_col in df.columns:
                plt.figure(figsize=(12, 6))
                
                # Filter out NaN values
                plot_data = df[df[improvement_col].notna()]
                
                if len(plot_data) > 0:
                    sns.boxplot(data=plot_data, x='technique', y=improvement_col)
                    plt.title(f'{metric.upper()} Improvement Distribution by Technique')
                    plt.xlabel('Preprocessing Technique')
                    plt.ylabel(f'{metric.upper()} Improvement')
                    plt.xticks(rotation=45, ha='right')
                    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
                    plt.tight_layout()
                    
                    boxplot_path = self.output_dir / f"{metric}_improvement_boxplot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                    plt.savefig(boxplot_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    logger.info(f"Saved {metric} boxplot to {boxplot_path}")
        
        # 3. Overall performance ranking
        if improvement_cols:
            plt.figure(figsize=(10, 8))
            
            # Calculate mean improvement across all metrics for each technique
            technique_scores = []
            for technique in techniques:
                technique_df = df[df['technique'] == technique]
                improvements = []
                for col in improvement_cols:
                    improvements.extend(technique_df[col].dropna().tolist())
                
                if improvements:
                    mean_score = np.mean(improvements)
                    technique_scores.append((technique, mean_score))
            
            # Sort by score
            technique_scores.sort(key=lambda x: x[1], reverse=True)
            
            if technique_scores:
                techniques_sorted, scores = zip(*technique_scores)
                
                plt.barh(range(len(techniques_sorted)), scores)
                plt.yticks(range(len(techniques_sorted)), techniques_sorted)
                plt.xlabel('Mean Quality Improvement Score')
                plt.title('Overall Technique Performance Ranking')
                plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
                
                # Color bars based on positive/negative improvement
                colors = ['green' if score > 0 else 'red' for score in scores]
                bars = plt.barh(range(len(techniques_sorted)), scores, color=colors, alpha=0.7)
                
                plt.tight_layout()
                
                ranking_path = self.output_dir / f"technique_ranking_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(ranking_path, dpi=300, bbox_inches='tight')
                plt.close()
                logger.info(f"Saved technique ranking to {ranking_path}")
    
    def print_summary_report(self) -> None:
        """Print a summary report of the evaluation results."""
        if not self.summary_stats:
            self.calculate_summary_statistics()
        
        print("\n" + "="*80)
        print("ARABIC HANDWRITTEN TEXT PREPROCESSING EVALUATION REPORT")
        print("="*80)
        
        # General info
        info = self.summary_stats['evaluation_info']
        print(f"\nEvaluation Date: {info['evaluation_date']}")
        print(f"Total Combinations Tested: {info['total_combinations']}")
        print(f"Unique Techniques: {info['unique_techniques']}")
        print(f"Unique Images: {info['unique_images']}")
        
        # Top performing techniques
        print(f"\n{'TECHNIQUE PERFORMANCE SUMMARY':<50}")
        print("-" * 80)
        
        technique_stats = self.summary_stats['technique_statistics']
        
        # Calculate overall scores for ranking
        technique_overall_scores = {}
        for technique, stats in technique_stats.items():
            improvements = stats.get('improvements', {})
            if improvements:
                # Calculate mean of mean improvements across all metrics
                mean_improvements = [metric_stats['mean'] for metric_stats in improvements.values()]
                overall_score = np.mean(mean_improvements) if mean_improvements else 0
                technique_overall_scores[technique] = overall_score
        
        # Sort techniques by overall score
        sorted_techniques = sorted(technique_overall_scores.items(), 
                                 key=lambda x: x[1], reverse=True)
        
        print(f"{'Rank':<5} {'Technique':<25} {'Overall Score':<15} {'Processed Images':<15}")
        print("-" * 80)
        
        for rank, (technique, score) in enumerate(sorted_techniques[:10], 1):
            count = technique_stats[technique]['count']
            print(f"{rank:<5} {technique:<25} {score:>10.4f}     {count:>10}")
        
        # Best improvements by metric
        print(f"\n{'BEST IMPROVEMENTS BY METRIC':<50}")
        print("-" * 80)
        
        metric_best = {}
        for technique, stats in technique_stats.items():
            improvements = stats.get('improvements', {})
            for metric, metric_stats in improvements.items():
                if metric not in metric_best or metric_stats['mean'] > metric_best[metric][1]:
                    metric_best[metric] = (technique, metric_stats['mean'])
        
        print(f"{'Metric':<20} {'Best Technique':<25} {'Mean Improvement':<15}")
        print("-" * 80)
        
        for metric, (best_technique, best_score) in metric_best.items():
            print(f"{metric:<20} {best_technique:<25} {best_score:>10.4f}")
        
        print("\n" + "="*80)


def main():
    """Main function to run the evaluation pipeline."""
    # Configuration
    SAMPLES_DIR = "samples"
    OUTPUT_DIR = "results"
    MAX_IMAGES_PER_BOOK = 3  # Limit for testing
    
    # Selected techniques for evaluation (None for all)
    SELECTED_TECHNIQUES = [
        'original',
        'gaussian_blur',
        'median_filter',
        'bilateral_filter',
        'clahe',
        'gamma_correction',
        'unsharp_masking',
        'edge_preserving',
        'otsu_threshold'
    ]
    
    try:
        # Initialize pipeline
        pipeline = EvaluationPipeline(SAMPLES_DIR, OUTPUT_DIR)
        
        # Run evaluation
        pipeline.run_comprehensive_evaluation(
            max_images_per_book=MAX_IMAGES_PER_BOOK,
            selected_techniques=SELECTED_TECHNIQUES
        )
        
        # Save results
        pipeline.save_results()
        
        # Generate visualizations
        pipeline.generate_visualizations()
        
        # Print summary report
        pipeline.print_summary_report()
        
        logger.info("Evaluation pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in evaluation pipeline: {str(e)}")
        raise


if __name__ == "__main__":
    main()
