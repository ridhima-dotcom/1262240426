#Feature selection using forward selection
from google.colab import files
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
import io
import pandas as pd

print("Please select your CSV file:")
uploaded = files.upload()

file_name = list(uploaded.keys())[0]
df = pd.read_csv(io.BytesIO(uploaded[file_name]))

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print(f"\nLoaded '{file_name}' with shape: {df.shape}")

model = RandomForestClassifier(n_estimators=50, random_state=42)

sfs = SequentialFeatureSelector(
    estimator=model,
    n_features_to_select=4, 
    direction='forward',     
    cv=5,                    
    scoring='accuracy'       
)

sfs.fit(X, y)

selected_mask = sfs.get_support()
chosen_features = X.columns[selected_mask]

print("\n--- Forward Selection Results ---")
print(f"Chosen features:\n{list(chosen_features)}")





# Feature Selection using Backward Selection

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from mlxtend.feature_selection import SequentialFeatureSelector as SFS

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=200)

sfs_backward = SFS(model,
                    k_features='best',
                    forward=False,
                    floating=False,
                    scoring='accuracy',
                    cv=5)

sfs_backward = sfs_backward.fit(X_train, y_train)

print(sfs_backward.k_feature_names_)
print(sfs_backward.k_score_)



# Unsupervised Learning using K-Means Clustering

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

df = pd.DataFrame(X, columns=iris.feature_names)
df['Cluster'] = clusters
print(df.head())

print(kmeans.cluster_centers_)




# Supervised Learning using Decision Tree Classifier

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

iris = load_iris()
X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y
print(df.head())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
