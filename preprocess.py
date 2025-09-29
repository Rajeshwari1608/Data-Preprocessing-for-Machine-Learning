import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


df = pd.read_csv("iris.csv")  


imputer = SimpleImputer(strategy='mean')
num_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
df[num_cols] = imputer.fit_transform(df[num_cols])

label_encoder = LabelEncoder()
df['species'] = label_encoder.fit_transform(df['species'])  

scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

X = df[num_cols]
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
