import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Data penjualan dan harga
penjualan = np.array([6,5,5,4,4,3,2,2,2,1])
harga = np.array([16000,18000,27000,34000,50000,68000,65000,81000,85000,90000])

# Visualisasi data penjualan vs harga
plt.scatter(penjualan, harga)
plt.xlabel("Penjualan")
plt.ylabel("Harga")
plt.show()

# Melakukan regresi linear
penjualan = penjualan.reshape(-1,1)  # ubah bentuk array agar sesuai
linreg = LinearRegression()
linreg.fit(penjualan, harga)

# Menampilkan koefisien dan intercept
plt.scatter(penjualan, harga, color='red')
plt.plot(penjualan, linreg.predict(penjualan))
plt.title("Regresi Linear Penjualan vs Harga")
plt.xlabel("Penjualan")
plt.ylabel("Harga")
plt.show()
