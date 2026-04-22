# IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

plt.rcParams['figure.figsize'] = (10, 6)


# LOAD DATASET

df = pd.read_csv("global air pollution dataset.csv")


# BASIC EXPLORATION

print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())
print("\nStatistical Summary:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())


# DATA CLEANING

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)


# 1. AQI DISTRIBUTION

plt.figure()
plt.hist(df['AQI Value'], bins=30)
plt.title("Distribution of AQI Values")
plt.xlabel("AQI Value")
plt.ylabel("Frequency")
plt.show()


# 2. AQI CATEGORY COUNT (BAR)

plt.figure()
sns.countplot(x='AQI Category', data=df)
plt.title("AQI Category Distribution")
plt.xticks(rotation=45)
plt.show()


# 3. PIE CHART

category_counts = df['AQI Category'].value_counts()

plt.figure()
plt.pie(category_counts, labels=category_counts.index, autopct='%1.1f%%')
plt.title("AQI Category Distribution (Pie Chart)")
plt.show()


# 4. DONUT CHART

plt.figure()

wedges, texts, autotexts = plt.pie(
    category_counts,
    labels=category_counts.index,
    autopct='%1.1f%%',
    startangle=90
)

centre_circle = plt.Circle((0, 0), 0.70, fc='white')
fig = plt.gcf()
fig.gca().add_artist(centre_circle)

plt.title("AQI Category Distribution (Donut Chart)")
plt.axis('equal')
plt.show()


# 5. POLLUTANT DISTRIBUTION (BOXPLOT)

pollutants = ['CO AQI Value', 'Ozone AQI Value', 'NO2 AQI Value', 'PM2.5 AQI Value']

plt.figure()
df[pollutants].boxplot()
plt.title("Pollutant Distribution")
plt.xticks(rotation=45)
plt.show()


# 6. CORRELATION HEATMAP

plt.figure()
corr = df[pollutants + ['AQI Value']].corr()
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.show()


# 7. TOP 10 MOST POLLUTED CITIES (BAR)

top_cities = df.sort_values(by='AQI Value', ascending=False).head(10)

plt.figure()
plt.barh(top_cities['City'], top_cities['AQI Value'])
plt.xlabel("AQI Value")
plt.ylabel("City")
plt.title("Top 10 Most Polluted Cities")
plt.show()


# 8. COUNTRY-WISE AQI (BAR)

country_aqi = df.groupby('Country')['AQI Value'].mean().sort_values(ascending=False).head(10)

plt.figure()
country_aqi.plot(kind='bar')
plt.title("Top 10 Countries by Average AQI")
plt.ylabel("Average AQI")
plt.show()


# 9. SCATTER PLOT (PM2.5 vs AQI)

plt.figure()
sns.scatterplot(x='PM2.5 AQI Value', y='AQI Value', data=df)
plt.title("PM2.5 vs AQI")
plt.show()


# 10. PAIRPLOT

sns.pairplot(df[pollutants + ['AQI Value']])
plt.show()


# 11. MACHINE LEARNING MODEL

X = df[pollutants]
y = df['AQI Value']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Performance:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))


# 12. ACTUAL vs PREDICTED

plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")
plt.title("Actual vs Predicted AQI")
plt.show()


# 13. FEATURE IMPORTANCE

importance = model.coef_

plt.figure()
plt.bar(pollutants, importance)
plt.title("Feature Importance")
plt.xticks(rotation=45)
plt.show()
