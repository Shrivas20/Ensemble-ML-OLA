# Ola Ride Cancellation Prediction 🚕

This repository contains a business case study for **Ola**, focusing on one of its key operational challenges: ride cancellations. The project goal is to build a robust machine learning model that can accurately predict whether a newly booked ride will be canceled.

By leveraging advanced **Ensemble Methods**, this analysis aims to identify the key factors driving cancellations and provide a predictive tool to help Ola proactively manage its bookings, reduce revenue loss, and improve both driver and customer satisfaction.

---

## 🎯 Project Goal

The primary objective is to develop a high-accuracy classification model that predicts the **"cancellation"** status of a ride. This model will help Ola identify high-risk bookings, allowing them to implement targeted interventions (e.g., incentives, better driver allocation) to reduce the cancellation rate.

## 🛠️ Tech Stack

This project utilizes a powerful stack for data science and machine learning:

* **Data Analysis:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Statistical Analysis:** `statsmodels`
* **Machine Learning:** `scikit-learn`
* **Advanced Models:** `xgboost`

---

## 🚀 Project Workflow

This analysis follows a comprehensive workflow, moving from raw data to a production-ready ensemble model.

### 1. Data Cleaning & Exploration (EDA)
* Loaded the `ola.csv` dataset.
* Checked for and handled missing values and duplicates.
* Performed deep **Univariate and Bivariate Analysis** to understand the dataset's characteristics and find initial insights.
* Visualized key features like `gender`, `type_of_cab`, `from_area`, and `to_area` to understand their relationship with ride cancellations.

### 2. Feature Engineering & Preprocessing
* Treated outliers in numerical features to ensure they didn't skew the model.
* Checked for multicollinearity using **VIF** (Variance Inflation Factor) and dropped redundant features.
* Encoded categorical features using One-Hot Encoding to make them machine-readable.
* Split the data into training and testing sets.
* Applied **StandardScaler** to normalize the numerical features, ensuring all variables contribute equally to the model.

### 3. Model Building: The Ensemble Approach
* This project tests and compares multiple classification algorithms to find the most powerful predictor:
    * **Baseline Model:** `Logistic Regression`
    * **Tree-Based Models:** `Decision Tree Classifier`, `Random Forest Classifier`
    * **Boosting Models:** `AdaBoost`, `Gradient Boosting`, `XGBoost`
* **Final Model (Voting Classifier):** To maximize performance, a **Voting Classifier** was built. This ensemble model combines the predictions of the strongest individual models (Logistic Regression, Random Forest, and Gradient Boosting) to make a final, more robust prediction.

### 4. Model Evaluation & Selection
* All models were rigorously evaluated on the test set using key classification metrics:
    * **Accuracy Score**
    * **Confusion Matrix** (to analyze True/False Positives and Negatives)
    * **Classification Report** (Precision, Recall, F1-Score)
    * **ROC AUC Score** and **ROC Curve**
* The final **Voting Classifier** was selected as the best-performing model, offering the optimal balance of accuracy and generalization.

---

## 📂 How to Use

To run this analysis yourself:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
    cd YOUR_REPO_NAME
    ```

2.  **Install the required libraries:**
    ```bash
    pip install pandas numpy matplotlib seaborn statsmodels scikit-learn xgboost jupyter
    ```

3.  **Run the Jupyter Notebook:**
    ```bash
    jupyter notebook "Ola_Ensembler_BusinessCase.ipynb"
    ```
