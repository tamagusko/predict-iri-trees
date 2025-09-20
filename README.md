# Machine Learning Applied to Transportation Engineering
## Pavement Performance Prediction Using Tree-Based Algorithms

### Educational Material for Doctoral Course (IME Class 2025)

This repository contains educational material demonstrating the application of machine learning in transportation engineering, specifically for predicting pavement performance using tree-based algorithms. The work is based on the research paper by Tamagusko & Ferreira (2025).

## 📖 Learning Objectives

After completing this tutorial, students will be able to:
- Understand how machine learning applies to transportation engineering problems
- Work with real pavement performance data from the LTPP database
- Implement and compare Decision Tree, Random Forest, and XGBoost algorithms
- Evaluate model performance using appropriate metrics (R², RMSE, MAE)
- Interpret results in the context of pavement management systems

## 🛣️ Problem Overview

This case study focuses on predicting the **International Roughness Index (IRI)** of flexible pavements using:
- **Structural Number (SN)**: Pavement structural capacity
- **Annual Average Daily Truck Traffic (AADTT)**: Traffic loading
- **Climate data**: Temperature and precipitation
- **Time**: Year of measurement

The models predict pavement deterioration to support maintenance decision-making in transportation agencies.

## 📊 Dataset

- **Source**: Long-Term Pavement Performance (LTPP) InfoPave database
- **Sections**: 55 experimental pavement sections (US, Canada, Puerto Rico)
- **Data points**: 2,203 observations after cleaning
- **Time period**: 1989-2017
- **Pavement types**: Asphalt concrete on granular/bound bases

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- Git

### Setup Instructions

1. **Clone and navigate to repository**
   ```bash
   git clone <repository-url>
   cd predict-iri-trees
   ```

2. **Switch to the class branch**
   ```bash
   git checkout ime_class_2025
   ```

3. **Create virtual environment**
   ```bash
   python -m venv venv
   ```

4. **Activate virtual environment**
   ```bash
   # Linux/Mac:
   source venv/bin/activate

   # Windows:
   venv\Scripts\activate
   ```

5. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

6. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook main.ipynb
   ```

## 📝 Notebook Structure

The educational notebook is organized into the following sections:

1. **Introduction & Learning Objectives**
2. **Literature Review & Background**
3. **Data Loading & Exploration**
4. **Data Preprocessing & Quality Assessment**
5. **Exploratory Data Analysis**
6. **Model Setup & Configuration**
7. **Model Training**
8. **Feature Importance Analysis**
9. **Model Evaluation & Comparison**
10. **Results Visualization**
11. **Discussion & Transportation Engineering Applications**
12. **Conclusions & Future Work**

## 📈 Key Results

| Algorithm | R² | RMSE | MAE | Best Use Case |
|-----------|----|----- |-----|---------------|
| Decision Tree | 0.80 | 0.25 | 0.19 | High interpretability |
| Random Forest | 0.95 | 0.12 | 0.09 | Balanced performance |
| **XGBoost** | **0.98** | **0.08** | **0.06** | **Best accuracy** |

## 🔬 Research Citation

This educational material is based on:

**Tamagusko, T., & Ferreira, A. (2025).** Pavement Performance Prediction using Machine Learning: Supervised Learning with Tree-Based Algorithms. *Transportation Research Procedia*, 82, 2521-2531.

```bibtex
@article{Tamagusko2025,
  title={Pavement Performance Prediction using Machine Learning: Supervised Learning with Tree-Based Algorithms},
  author={Tamagusko, Tiago and Ferreira, Adelino},
  journal={Transportation Research Procedia},
  volume={82},
  pages={2521--2531},
  year={2025},
  publisher={Elsevier}
}
```

## 🎯 Educational Applications

This material is suitable for:
- Graduate courses in transportation engineering
- Machine learning applications in civil engineering
- Pavement management system design
- Data science in infrastructure

## 📚 Additional Resources

- [LTPP InfoPave Database](https://infopave.fhwa.dot.gov/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)

## ⚖️ License

This educational material is licensed under [CC-BY-NC-ND-4.0](LICENSE)

----

Please direct issues, bug reports and pull requests to this GitHub page. To contact me directly, send email to tamagusko@gmail.com.

-- Tiago

## License

[CC-BY-NC-ND-4.0](LICENSE) (c) 2023, [Tiago Tamagusko](https://github.com/tamagusko).
