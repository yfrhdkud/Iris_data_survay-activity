import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Iris Dataset.csv")
num_df = df.select_dtypes(include="number")
df.isnull().sum()
df.head()
df.describe

Labels = ["Id", "SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalLengthCm"]

for label in Labels:
    print(f"Distibution of iris{label}")
    sns.displot(df[label])
    plt.show()

sns.heatmap(num_df.corr())
plt.show()

Labels = ["Id", "SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalLengthCm"]
for label in Labels:
    print(f"Skewness of {label}")
    print(df[label].skew())