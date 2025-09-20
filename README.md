# Machine Learning Applied to Transportation Engineering
## Pavement Performance Prediction Using Tree-Based Algorithms

**Educational Material for Doctoral Course (IME Class 2025)**

This repository demonstrates machine learning applications in transportation engineering, focusing on predicting pavement performance using tree-based algorithms with real LTPP database data.

## Learning Objectives

Students will learn to:
- Apply machine learning to transportation engineering problems
- Work with real pavement performance data from the LTPP database
- Implement and compare Decision Tree, Random Forest, and XGBoost algorithms
- Evaluate model performance using R², RMSE, and MAE metrics
- Interpret results for pavement management systems

## Problem Overview

Predict **International Roughness Index (IRI)** of flexible pavements using:
- **Structural Number (SN)**: Pavement structural capacity
- **Annual Average Daily Truck Traffic (AADTT)**: Traffic loading
- **Climate data**: Temperature and precipitation
- **Time**: Year of measurement

## Setup Instructions

### Prerequisites
- Python 3.8 or higher
- Git

### Environment Setup

1. **Clone repository**
   ```bash
   git clone <repository-url>
   cd predict-iri-trees
   git checkout ime_class_2025
   ```

2. **Create and activate virtual environment**
   ```bash
   # Create virtual environment
   python -m venv venv

   # Activate virtual environment
   # Linux/Mac:
   source venv/bin/activate

   # Windows:
   venv\Scripts\activate
   ```

3. **Install dependencies and run**
   ```bash
   pip install -r requirements.txt
   jupyter notebook main.ipynb
   ```

## Dataset Information

- **Source**: Long-Term Pavement Performance (LTPP) InfoPave database
- **Data points**: 39,471 observations after cleaning
- **Time period**: 1989-2017
- **Geographic coverage**: US, Canada, Puerto Rico

## Key Results

| Algorithm | R² | RMSE (m/km) | MAE (m/km) | Best Use Case |
|-----------|----|-----------:|----------:|---------------|
| Decision Tree | 0.515 | 0.446 | 0.302 | High interpretability |
| Random Forest | 0.628 | 0.390 | 0.271 | Balanced performance |
| **XGBoost** | **0.966** | **0.117** | **0.049** | **Best accuracy** |

## Research Citation

**Tamagusko, T., & Ferreira, A. (2025).** Pavement Performance Prediction using Machine Learning: Supervised Learning with Tree-Based Algorithms. *Transportation Research Procedia*, 82, 2521-2531.

## License

[CC-BY-NC-ND-4.0](LICENSE) (c) 2023, [Tiago Tamagusko](https://github.com/tamagusko).

**Contact**: tamagusko@gmail.com
