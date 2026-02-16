import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import tkinter as tk

# Dataset [cite: 47, 48]
data = {
    "Size": [150, 280, 450, 600, 750, 900, 1100, 1300, 1400, 1500],
    "Congestion": [0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.65, 0.7, 0.8, 0.9],
    "Latency": [35, 48, 60, 78, 96, 110, 135, 150, 170, 195]
}
df = pd.DataFrame(data)

# Build Model [cite: 50]
X = df[['Size', 'Congestion']]
y = df['Latency']
model = LinearRegression().fit(X, y)
r2 = metrics.r2_score(y, model.predict(X)) # [cite: 53]

# Identify Influencer [cite: 51]
influence = "Congestion Level" if model.coef_[1] > model.coef_[0] else "Packet Size"

# Result Screen
root = tk.Tk()
root.title("Activity 6 Results")
results = f"R2 Score: {r2:.4f}\n" \
          f"Greatest Influencer: {influence}\n\n" \
          f"Coefficients:\n" \
          f"Packet Size: {model.coef_[0]:.4f}\n" \
          f"Congestion: {model.coef_[1]:.4f}"
tk.Label(root, text=results, font=("Arial", 12), padx=20, pady=20).pack()
root.mainloop()