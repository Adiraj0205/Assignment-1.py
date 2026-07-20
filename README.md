# AI-ML Assignment 1: Medical Insurance Cost Prediction

## Objective
The goal of this assignment is to develop a **Multiple Linear Regression** model to estimate and predict medical insurance charges based on demographic and health-related features of customers, including age, sex, BMI, number of children, smoking status, and region.

## Dataset Link
- **Kaggle Dataset:** [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- **Data Source URL (Public Mirror):** `https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv`

## Libraries Used
- **Pandas:** Data manipulation, ingestion, and exploratory analysis.
- **NumPy:** Numeric operations and array calculations.
- **Scikit-Learn:** Model development, train-test splitting, regression, and model evaluation metrics.
- **Matplotlib & Seaborn:** Data visualization and plotting regression performance.

## Methodology

### 1. Data Understanding (Task 1)
- The dataset was loaded into a Pandas DataFrame.
- **Numerical Features:** `age`, `bmi`, `children`
- **Categorical Features:** `sex`, `smoker`, `region`
- **Target Variable:** `charges` (the continuous medical cost to be predicted).

### 2. Data Preprocessing (Task 2)
- Checked for null or missing values (the dataset contains zero missing values).
- Encoded categorical variables using dummy encoding (One-Hot Encoding with `drop_first=True`) to prevent multicollinearity and the dummy variable trap:
  - `sex` was encoded into `sex_male`.
  - `smoker` was encoded into `smoker_yes`.
  - `region` was encoded into `region_northwest`, `region_southeast`, and `region_southwest` (using `region_northeast` as the reference class).
- Partitioned the preprocessed dataset into an **80% training set** (1,070 records) and a **20% testing set** (268 records) with a random state of 42 to ensure reproducibility.

### 3. Model Development (Task 3)
- Constructed a Multiple Linear Regression model from Scikit-Learn:
  \[
  y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_k x_k
  \]
- Trained the model on the 80% training subset.
- Generated predictions on the 20% test subset.

### 4. Model Evaluation (Task 4)
- Computed evaluation metrics on the test subset to assess predictive capability.
- Plotted an Actual vs. Predicted scatter plot (visualizing error margins).
- Documented key model observations.

---

## Results

### Model Performance Metrics
- **Mean Absolute Error (MAE):** 4,181.1945
- **Mean Squared Error (MSE):** 33,596,915.8514
- **Root Mean Squared Error (RMSE):** 5,796.2847
- **R² Score:** 0.7836 (The model explains approximately 78.4% of the variance in test medical insurance charges).

### Model Coefficients & Intercept
- **Intercept:** -11,931.2191

| Feature | Coefficient ($) | Interpretation |
| :--- | :---: | :--- |
| **smoker_yes** | 23,651.1289 | Smokers pay $23,651.13 more on average compared to non-smokers (all else equal). |
| **children** | 425.2788 | Each additional child increases predicted charges by $425.28. |
| **bmi** | 337.0926 | Each unit increase in Body Mass Index (BMI) increases predicted charges by $337.09. |
| **age** | 256.9757 | Each additional year of age increases predicted charges by $256.98. |
| **sex_male** | -18.5917 | Males pay approximately $18.59 less on average than females. |
| **region_northwest** | -370.6773 | northwest residents pay $370.68 less than northeast residents. |
| **region_southeast** | -657.8643 | southeast residents pay $657.86 less than northeast residents. |
| **region_southwest** | -809.7994 | southwest residents pay $809.80 less than northeast residents. |

### Actual vs. Predicted Plot
The scatter plot is saved in the repository as `evaluation_plot.png`. It visualizes the predicted charges against the actual charges.
- The red dashed diagonal line represents the perfect prediction line (\(y = x\)).
- Colored data points indicate the magnitude of absolute error.

---

## Conclusion
This assignment successfully implemented a Multiple Linear Regression model to predict medical insurance charges, achieving an R² score of approximately 78.4% on the test data. The key finding is that smoking status is the single most dominant factor affecting charges, followed by age and BMI, both of which show significant positive correlations with charges. The model's coefficients confirm that smokers are charged over $23,600 more on average compared to non-smokers. A major limitation of this linear regression model is its assumption of linear relationships, which prevents it from capturing important interaction effects—such as the compounded effect of high BMI combined with smoking—resulting in systematic underpredictions for certain high-risk groups as highlighted in the residual analysis.
