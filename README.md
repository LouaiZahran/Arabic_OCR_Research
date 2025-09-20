# Arabic Handwritten Text Preprocessing Framework

A minimal Python framework for testing different preprocessing techniques on Arabic handwritten text documents. The framework evaluates the quality of preprocessing results using various non-reference image quality assessment metrics including BRISQUE, NIQE, PIQE, and other reliable quality measures.

## Features

### Preprocessing Techniques
- **Noise Reduction**: Gaussian blur, median filter, bilateral filter, non-local means denoising
- **Deblurring**: Wiener filter, unsharp masking
- **Contrast Enhancement**: Histogram equalization, CLAHE, gamma correction
- **Morphological Operations**: Opening, closing for noise removal and gap filling
- **Advanced Filtering**: Edge-preserving filter, anisotropic diffusion

### Quality Assessment Metrics
- **BRISQUE**: Blind/Referenceless Image Spatial Quality Evaluator
- **NIQE**: Natural Image Quality Evaluator  
- **PIQE**: Perception-based Image Quality Evaluator
- **Sharpness Measures**: Laplacian variance, gradient magnitude variance
- **Information Content**: Entropy measure
- **Visual Quality**: Contrast measure, SNR estimation, edge density
- **Texture Analysis**: Local Binary Pattern uniformity

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd Arabic_OCR_Research
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run a quick evaluation with default settings:
```bash
python run_evaluation.py --quick-test
```

### Full Evaluation

Run comprehensive evaluation on all images:
```bash
python run_evaluation.py --max-images 5
```

### Custom Configuration

Specify custom parameters:
```bash
python run_evaluation.py --samples-dir samples --output-dir my_results --max-images 3 --techniques gaussian_blur clahe bilateral_filter
```

### Command Line Options

- `--samples-dir`: Path to samples directory (default: samples)
- `--output-dir`: Path to save results (default: results)  
- `--max-images`: Maximum images per book folder (default: 3)
- `--techniques`: Specific techniques to evaluate
- `--quick-test`: Run quick test with minimal techniques
- `--list-techniques`: List all available techniques

## Framework Structure

```
Arabic_OCR_Research/
├── preprocessing_framework.py    # Core preprocessing techniques
├── quality_metrics.py           # Quality assessment metrics
├── evaluation_pipeline.py       # Main evaluation pipeline
├── run_evaluation.py           # Command-line runner
├── requirements.txt            # Python dependencies
├── samples/                    # Input images directory
│   ├── Book 1/
│   ├── Book 2/
│   └── ...
└── results/                    # Output results directory
    ├── detailed_results_*.csv
    ├── summary_stats_*.json
    └── *.png (visualizations)
```

## Output Files

The framework generates several types of output:

1. **Detailed Results** (`detailed_results_*.csv`): Complete evaluation data for all image-technique combinations
2. **Summary Statistics** (`summary_stats_*.json`): Aggregated statistics by technique and metric
3. **Visualizations**:
   - Improvement heatmap showing technique performance across metrics
   - Box plots for key quality metrics
   - Overall technique performance ranking

## Sample Data

The framework expects image files in the `samples/` directory organized in book folders:
- Supported formats: TIFF, JPEG, PNG, BMP
- Current sample structure: Book 1/, Book 2/, Book 3 & 7/, etc.
- Each book folder contains Arabic handwritten document images

## Interpreting Results

### Quality Metrics Interpretation

**Lower is Better:**
- BRISQUE, NIQE, PIQE scores (closer to 0 indicates better quality)

**Higher is Better:**
- Laplacian variance, gradient variance (higher = sharper)
- Entropy (higher = more information content)
- Contrast measure (higher = better contrast)
- SNR estimate (higher = better signal-to-noise ratio)
- Edge density (higher = more preserved details)

### Improvement Scores
- Positive improvement = technique enhanced the image quality
- Negative improvement = technique degraded the image quality
- Zero improvement = no significant change

## Customization

### Adding New Preprocessing Techniques

Add new methods to the `PreprocessingTechniques` class in `preprocessing_framework.py`:

```python
@staticmethod
def my_custom_technique(image: np.ndarray, param1: float = 1.0) -> np.ndarray:
    # Your preprocessing logic here
    return processed_image
```

### Adding New Quality Metrics

Add new methods to the `QualityMetrics` class in `quality_metrics.py`:

```python
@staticmethod
def my_custom_metric(image: np.ndarray) -> float:
    # Your quality assessment logic here
    return quality_score
```

## Example Results

The framework provides comprehensive analysis including:
- Technique performance ranking
- Best improvements by metric
- Statistical analysis (mean, std, median, min, max)
- Visual comparisons through heatmaps and plots

## Requirements

- Python 3.7+
- OpenCV
- NumPy
- SciPy
- scikit-image
- Pillow
- Matplotlib
- Pandas
- tqdm
- seaborn

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add your preprocessing technique or quality metric
4. Test with the evaluation pipeline
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@misc{arabic_preprocessing_framework,
  title={Arabic Handwritten Text Preprocessing Framework},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/Arabic_OCR_Research}
}
```
