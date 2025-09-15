Name: Mula Ganesh

Roll No: DA25M019

# Fraud Detection Model with GMM-Based Synthetic Data Generation

## Overview

This project implements a fraud detection model using Gaussian Mixture Model (GMM)-based synthetic data generation to handle class imbalance in the credit card fraud dataset. The workflow includes data analysis, baseline model training, GMM implementation for synthetic minority oversampling, and model evaluation.

---

## Project Structure

### 1. **Data Loading and Analysis**

- Loaded the credit card fraud dataset (`creditcard.csv`).
  
- Checked for missing values and data types.
  
- Scaled the `Time` and `Amount` columns using `StandardScaler`.
  
- Visualized class distribution (highly imbalanced: 0.1727% fraud cases).

### 2. **Baseline Model**

- Split data into training and test sets (stratified to preserve class distribution).
  
- Trained a Logistic Regression model on imbalanced data.
  
- Evaluated using accuracy, precision, recall, F1-score, and confusion matrix.
  
- **Results**:
- 
  - Accuracy: 99.92%
    
  - Precision: 82.89%
    
  - Recall: 64.29%
    
  - F1-score: 72.41%

### 3. **GMM-Based Synthetic Sampling**
- Separated majority and minority classes from the training data.
  
- Used Gaussian Mixture Model (GMM) to model the minority class distribution.
  
- Selected optimal number of GMM components using AIC/BIC scores.
  
- Generated synthetic samples for the minority class to balance the dataset.

### 4. **Model Retraining and Evaluation**
- Combined synthetic minority samples with clustered undersampled majority class.
  
- Retrained Logistic Regression on the balanced dataset.
  
- Evaluated performance on the original imbalanced test set.

---

## Key Techniques
- **GMM for Synthetic Sampling**: Captures multimodality and complex distributions of the minority class better than SMOTE.
  
- **Clustering-Based Undersampling (CBU)**: Reduces majority class samples using clustering to maintain data structure.
  
- **Evaluation Metrics**: Focused on precision, recall, and F1-score due to class imbalance.

---

## Results

- The GMM-based approach improved recall and F1-score compared to the baseline, demonstrating better fraud detection capabilities.
  
- Detailed metrics and confusion matrices are provided in the notebook.

---

## How to Run
1. Install required libraries:
   
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
   ```
   
2. Place `creditcard.csv` in the `../Data/` directory.
   
3. Run the Jupyter notebook `Assignment4.ipynb` step-by-step.

---

## Conclusion

The GMM-based synthetic sampling method effectively handles class imbalance, improving model performance in detecting fraudulent transactions. This approach is particularly useful for real-world imbalanced datasets where traditional methods like SMOTE may fall short.

For detailed code and visualizations, refer to the `Assignment4.ipynb` notebook.
