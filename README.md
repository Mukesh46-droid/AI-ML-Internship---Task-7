# Project: Support Vector Machine (SVM) for Classification

## Task 7: AI & ML Internship

This project is an implementation of a Support Vector Machine (SVM) to perform binary classification on the Breast Cancer dataset.

### Objective
The main goal is to build, visualize, and evaluate SVM models with different kernels (linear and RBF) and to understand the effect of hyperparameter tuning.

### Tools and Libraries
*   **Python**
*   **Scikit-learn**: For implementing the SVM model and data processing.
*   **NumPy**: For numerical operations.
*   **Matplotlib**: For visualizing the decision boundaries.
*   **Jupyter Notebook** (or any Python IDE)

### Steps Completed
1.  **Data Loading and Preparation**:
    *   The Breast Cancer dataset from `scikit-learn` was loaded.
    *   The data was scaled using `StandardScaler` to ensure all features have a similar scale.
    *   Principal Component Analysis (PCA) was applied to reduce the data's dimensions to two for visualization purposes.
    *   The dataset was split into training (70%) and testing (30%) sets.

2.  **Linear SVM**:
    *   An SVM with a `linear` kernel was trained on the 2D training data.
    *   The decision boundary was visualized to show how the model separates the two classes.

3.  **RBF Kernel SVM**:
    *   An SVM with a Radial Basis Function (`rbf`) kernel was trained.
    *   The decision boundary was visualized, showing its ability to handle non-linear separation.

4.  **Hyperparameter Tuning**:
    *   `GridSearchCV` was used to find the optimal values for the `C` (regularization) and `gamma` hyperparameters.
    *   5-fold cross-validation was performed to ensure the model's performance is robust.

5.  **Evaluation**:
    *   The best model found during the grid search was evaluated on the test set, and its accuracy was calculated.
    *   The decision boundary of the final, tuned model was also visualized.

### How to Run the Code
1.  Clone the repository.
2.  Ensure you have Python and the required libraries (`scikit-learn`, `numpy`, `matplotlib`) installed.
    ```
    pip install scikit-learn numpy matplotlib
    ```
3.  Run the Python script `svm_task.py` or the Jupyter Notebook.

### Results
*   **Linear SVM**: Successfully created a linear separation boundary.
*   **RBF SVM**: Created a non-linear boundary that fits the data more flexibly.
*   **Tuned RBF SVM**: Achieved an accuracy of **95.91%** on the test set with optimized `C` and `gamma` values. The visualizations clearly show the improvement in the decision boundary.
