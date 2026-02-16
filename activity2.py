import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk

# Dataset [cite: 14, 15]
data = {
    "CPU_Load": [22, 35, 47, 55, 60, 70, 75, 82, 90, 95],
    "Response_Time": [80, 110, 140, 160, 180, 220, 240, 260, 310, 340]
}
df = pd.DataFrame(data)

# Compute Correlation [cite: 19]
correlation = df['CPU_Load'].corr(df['Response_Time'])

# Display Results [cite: 20]
root = tk.Tk()
root.title("Activity 2 Results")
results = f"Correlation: {correlation:.4f}\n\n" \
          f"Saturation Status: The server is approaching saturation.\n" \
          f"The nearly perfect linear trend suggests response time\n" \
          f"will continue to spike as load increases."
tk.Label(root, text=results, font=("Arial", 12), padx=20, pady=20).pack()
tk.Button(root, text="Show CPU Load Plot", command=root.destroy).pack()
root.mainloop()

plt.plot(df['CPU_Load'], df['Response_Time'], marker='o', color='red')
plt.title("CPU Load vs Response Time")
plt.xlabel("CPU Load (%)")
plt.ylabel("Response Time (ms)")
plt.show()