"""
Simple runner script for the Arabic handwritten text preprocessing evaluation.
This script provides an easy way to run the evaluation with different configurations.
"""

import argparse
import sys
from pathlib import Path
from evaluation_pipeline import EvaluationPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate preprocessing techniques on Arabic handwritten text documents"
    )
    
    parser.add_argument(
        "--samples-dir", 
        type=str, 
        default="samples",
        help="Path to the samples directory (default: samples)"
    )
    
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="results",
        help="Path to save results (default: results)"
    )
    
    parser.add_argument(
        "--max-images", 
        type=int, 
        default=3,
        help="Maximum number of images to process per book folder (default: 3)"
    )
    
    parser.add_argument(
        "--techniques", 
        nargs="+",
        help="Specific techniques to evaluate (default: all available)"
    )
    
    parser.add_argument(
        "--quick-test", 
        action="store_true",
        help="Run a quick test with minimal techniques and images"
    )
    
    parser.add_argument(
        "--list-techniques", 
        action="store_true",
        help="List all available preprocessing techniques and exit"
    )
    
    args = parser.parse_args()
    
    # Check if samples directory exists
    samples_path = Path(args.samples_dir)
    if not samples_path.exists():
        print(f"Error: Samples directory '{args.samples_dir}' does not exist!")
        sys.exit(1)
    
    # Initialize pipeline
    pipeline = EvaluationPipeline(args.samples_dir, args.output_dir)
    
    # List techniques if requested
    if args.list_techniques:
        print("Available preprocessing techniques:")
        for technique in pipeline.preprocessing.get_available_techniques():
            print(f"  - {technique}")
        sys.exit(0)
    
    # Configure for quick test
    if args.quick_test:
        max_images = 2
        selected_techniques = ['original', 'bilateral_filter', 'clahe', 'otsu_threshold']
        print("Running quick test with limited techniques and images...")
    else:
        max_images = args.max_images
        selected_techniques = args.techniques
    
    try:
        print(f"Starting evaluation...")
        print(f"Samples directory: {args.samples_dir}")
        print(f"Output directory: {args.output_dir}")
        print(f"Max images per book: {max_images}")
        
        if selected_techniques:
            print(f"Selected techniques: {', '.join(selected_techniques)}")
        else:
            print("Using all available techniques")
        
        # Run evaluation
        pipeline.run_comprehensive_evaluation(
            max_images_per_book=max_images,
            selected_techniques=selected_techniques
        )
        
        # Save results
        pipeline.save_results()
        
        # Generate visualizations
        pipeline.generate_visualizations()
        
        # Print summary report
        pipeline.print_summary_report()
        
        print(f"\nEvaluation completed successfully!")
        print(f"Results saved to: {args.output_dir}")
        
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
