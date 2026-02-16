import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import tkinter as tk

# Dataset [cite: 23]
X = np.array([1500, 3000, 4500, 5000, 6500, 7000, 8200, 9000, 9500, 10000]).reshape(-1, 1)
y = np.array([1200, 2500, 3500, 4000, 5200, 5600, 6300, 7100, 7500, 7900])

# Fit Model [cite: 25]
model = LinearRegression().fit(X, y)
prediction = model.predict([[8500]])[0] # [cite: 28]

# Results Window [cite: 26]
root = tk.Tk()
root.title("Activity 3 Results")
results = f"Slope (m): {model.coef_[0]:.4f}\n" \
          f"Intercept (c): {model.intercept_:.2f}\n\n" \
          f"PREDICTION for KSh 8,500: {prediction:.2f} Units"
tk.Label(root, text=results, font=("Arial", 12), padx=20, pady=20).pack()
tk.Button(root, text="Show Regression Line", command=root.destroy).pack()
root.mainloop()

# Plotting [cite: 27]
plt.scatter(X, y)
plt.plot(X, model.predict(X), color='green')
plt.title("Advert Spend vs Sales")
plt.show()