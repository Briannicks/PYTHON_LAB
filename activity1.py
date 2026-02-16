import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk

# Dataset [cite: 6]
data = {
    "Hours": [2.0, 4.5, 1.0, 6.5, 7.0, 3.5, 8.0, 5.0, 9.0, 2.5],
    "Marks": [18, 32, 10, 42, 40, 27, 46, 31, 48, 20]
}
df = pd.DataFrame(data)

# Compute Correlation [cite: 10]
correlation = df['Hours'].corr(df['Marks'])

# Display Results
root = tk.Tk()
root.title("Activity 1 Results")
results = f"Pearson Correlation Coefficient: {correlation:.4f}\n\n" \
          f"Comment: There is a strong positive correlation.\n" \
          f"As hours studied increase, CAT marks also increase."
tk.Label(root, text=results, font=("Arial", 12), padx=20, pady=20).pack()
tk.Button(root, text="Show Scatter Plot", command=root.destroy).pack()
root.mainloop()

# Plotting [cite: 9]
plt.scatter(df['Hours'], df['Marks'], color='blue')
plt.title("Hours Studied vs CAT Marks")
plt.xlabel("Hours Studied")
plt.ylabel("CAT Marks")
plt.show()