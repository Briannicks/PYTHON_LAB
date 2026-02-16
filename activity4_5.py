import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics

# --- DATASET SETUP (Activity 4 & 5) ---
data = {
    "Size": [800, 1200, 1500, 1800, 2000, 2200, 2500, 2600, 2800, 3000],
    "Bedrooms": [2, 3, 3, 4, 4, 4, 5, 4, 5, 5],
    "Age": [5, 10, 12, 8, 15, 20, 5, 7, 10, 12],
    "Price": [4500000, 6200000, 7000000, 8500000, 9200000, 9800000, 12000000, 11200000, 13000000, 14500000]
}
df = pd.DataFrame(data)

# --- ACTIVITY 4: MULTIPLE REGRESSION TASKS ---
X = df[['Size', 'Bedrooms', 'Age']]
y = df['Price']
model_full = LinearRegression().fit(X, y)  # Task 1: Fit model [cite: 33]

# Task 2 & 3: Coefficients and Accuracy
intercept = model_full.intercept_
coefs = dict(zip(X.columns, model_full.coef_))
r2_full = model_full.score(X, y) # Task 3 [cite: 35]

# Task 4: Prediction 
house_specs = [[2100, 4, 10]]
predicted_price = model_full.predict(house_specs)[0]

# --- ACTIVITY 5: MODEL EVALUATION TASKS ---
# Task 1: Split data (80% training, 20% testing) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Task 2: Train on training set [cite: 42]
model_eval = LinearRegression().fit(X_train, y_train)
y_pred = model_eval.predict(X_test)

# Task 3: Compute Metrics 
mae = metrics.mean_absolute_error(y_test, y_pred)
mse = metrics.mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2_eval = metrics.r2_score(y_test, y_pred)

# --- PREPARING DISPLAY TEXT (Working and Interpretations) ---
results_text = f"""
=========================================
      ACTIVITY 4 & 5: COMPLETE REPORT
=========================================

--- ACTIVITY 4: MODEL INTERPRETATION ---
Intercept: {intercept:,.2f}
Coefficients: 
  - Size: {coefs['Size']:.2f} (Price change per sq ft)
  - Bedrooms: {coefs['Bedrooms']:.2f} (Price change per bedroom)
  - Age: {coefs['Age']:.2f} (Price change per year of age)
Full Dataset R2 Accuracy: {r2_full:.4f}

PREDICTION (Task 4):
For Size=2100, Bed=4, Age=10
Predicted Price: KSh {predicted_price:,.2f}

--- ACTIVITY 5: EVALUATION WORKING ---
Metrics computed on 20% test set:
- MAE (Mean Absolute Error): {mae:,.2f}
- MSE (Mean Squared Error): {mse:,.2f}
- RMSE (Root Mean Squared Error): {rmse:,.2f}
- R2 Score: {r2_eval:.4f}

--- TASK 4: INTERPRETATION OF METRICS ---
1. MAE: The average magnitude of the errors in set of predictions.
2. MSE: The average squared difference between estimated and actual value.
3. RMSE: The standard deviation of the prediction errors.
4. R2: Indicates how well the Size, Bedrooms, and Age 
   explain the Price (closer to 1.0 is better).
"""

# --- GUI DISPLAY ---
def show_results():
    root = tk.Tk()
    root.title("Activity 4 & 5 Lab Results")
    root.geometry("600x650")
    
    # Text Box with Scrollbar
    text_box = tk.Text(root, font=("Courier", 10), padx=10, pady=10)
    text_box.insert(tk.END, results_text)
    text_box.config(state=tk.DISABLED) # Make it read-only
    text_box.pack(expand=True, fill='both')
    
    btn = tk.Button(root, text="Show Evaluation Graph", command=root.destroy)
    btn.pack(pady=10)
    root.mainloop()

show_results()

# --- PLOTTING ---
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, color='blue', label='Actual vs Predicted')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Fit')
plt.xlabel("Actual Price (KSh)")
plt.ylabel("Predicted Price (KSh)")
plt.title("Activity 5: Prediction Accuracy Graph")
plt.legend()
plt.show()