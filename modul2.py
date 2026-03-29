import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

df = pd.read_csv("FuelConsumptionCo2.csv")

#melihat 5 data teratas
df.head()

#memilih kolom yang akan digunakan
cdf = df[['ENGINESIZE','CYLINDERS','FUELCONSUMPTION_CITY','CO2EMISSIONS']]
cdf.head(9)

#plot data hubungan antara konsumsi bahan bakar di kota dengan emisi CO2
plt.scatter(cdf.FUELCONSUMPTION_CITY, cdf.CO2EMISSIONS, color='blue')
plt.xlabel("Fuel Consumption (City)")
plt.ylabel("CO2 Emissions")
plt.show()

#plot data hubungan antara ukuran mesin dengan emisi CO2
plt.scatter(cdf.ENGINESIZE, cdf.CO2EMISSIONS, color='blue')
plt.xlabel("Engine Size")
plt.ylabel("CO2 Emissions")
plt.show()

#memisahkan data menjadi data training dan data uji
msk = np.random.rand(len(df)) < 0.8
train = cdf[msk]
test = cdf[~msk]

#melakukan regresi linear pada data training
regr = LinearRegression()
train_x = np.asanyarray(train[['ENGINESIZE']])
train_y = np.asanyarray(train[['CO2EMISSIONS']])
regr.fit(train_x, train_y)

#menampilkan koefisien dan intercept dari model regresi linear
print("Coefficients:", regr.coef_)
print("Intercept:", regr.intercept_)

#plot data training dan garis regresi linear
plt.scatter(train.ENGINESIZE, train.CO2EMISSIONS, color='blue')
plt.plot(train_x, regr.coef_[0][0]*train_x + regr.intercept_[0], '-r')
plt.xlabel("Engine Size")
plt.ylabel("CO2 Emissions")
plt.show()
