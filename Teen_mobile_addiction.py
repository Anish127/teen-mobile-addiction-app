#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report,roc_auc_score


# In[2]:


data=pd.read_csv(r"C:\Users\LENOVO\Downloads\teen_phone_addiction_dataset.csv")
data


# In[3]:


data.info()


# In[4]:


data.isnull().sum()


# In[5]:


data['Total_Entertainment_time']=data['Time_on_Social_Media']+data['Time_on_Gaming']
data['Phone_Checks_per_Hour'] = data['Phone_Checks_Per_Day'] / data['Daily_Usage_Hours']
data['Addiction_Level_cat']=pd.cut(data['Addiction_Level'],bins=[-1,3,7,10],
labels=[0,1,2])
data['Academic_Performance_cat']=pd.cut(data['Academic_Performance'],bins=[0,33,66,100],
labels=[0,1,2])
data['Academic_Performance_cat']
data['Depression_Level_cat']=pd.cut(data['Depression_Level'],bins=[0,3,5,10],
labels=[0,1,2])
data['Depression_Level_cat']


# In[6]:


data.describe()


# In[7]:


plt.figure(figsize=(8,5))
sns.barplot(data, x='Gender', y='Daily_Usage_Hours', errorbar='sd', palette='pastel')
plt.figure(figsize=(8,5))
plt.title('Average Daily Phone Usage Hours by Gender')
plt.ylabel('Daily_Usage_Hours')
plt.xlabel('Gender')
plt.show()



# In[8]:


# Replace 'Daily Usage Hours' with the correct column name if needed
plt.figure(figsize=(8,5))
sns.histplot(data['Daily_Usage_Hours'], kde=True, bins=20, color='skyblue')
plt.title('Distribution of Daily Screen Time')
plt.xlabel('Daily Usage Hours')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()


# In[9]:


plt.figure(figsize=(10,6))
sns.barplot(data, x='Age', y='Total_Entertainment_time', errorbar='sd', palette='muted')
plt.title('Average Time on Social Media by Age')
plt.xlabel('Age')
plt.ylabel('Time on Social Media (hours)')
plt.xticks(rotation=45)
plt.grid(True)
plt.show()


# In[10]:


import matplotlib.pyplot as plt

# Temporarily map the depression levels
temp_usage = data.groupby(data['Depression_Level_cat'].replace({0: 'Low', 1: 'Medium', 2: 'High'}))['Daily_Usage_Hours'].mean()

# Plot the pie chart
plt.figure(figsize=(8, 6))
temp_usage.plot.pie(autopct='%1.1f%%', startangle=140, cmap='Set3')
plt.title('Depression Effect on Daily Usage')
plt.ylabel('')  # Hide y-label for cleaner look
plt.show()

                                    


# In[11]:


age_addiction=data.groupby('Age')['Addiction_Level'].mean().reset_index()
plt.figure(figsize=(12,6))
sns.lineplot(data=age_addiction, x='Age', y='Addiction_Level', marker='o', color='green')
plt.title('Line Plot: Age vs Addiction_Level')
plt.xlabel('Age')
plt.ylabel('Average Addiction_Level')
plt.grid(True)
plt.tight_layout()
plt.show()


# In[12]:


grouped_time=data.groupby('Age')[['Time_on_Social_Media', 'Time_on_Gaming', 'Time_on_Education']].mean().reset_index()
plt.figure(figsize=(12,6))
sns.lineplot(data=grouped_time,x='Age',y='Time_on_Social_Media', marker='o', label='Social Media')
sns.lineplot(data=grouped_time, x='Age', y='Time_on_Gaming', marker='o', label='Gaming')
sns.lineplot(data=grouped_time, x='Age', y='Time_on_Education', marker='o', label='Education',color='red')
plt.title('Line Plot: Age vs Time Spent on Activities')
plt.xlabel('Age')
plt.ylabel('Average Time (hours)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# In[13]:


df=data.drop('Addiction_Level',axis=1)
df.dropna(inplace=True)
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Option A: Drop rows with NaN
df.dropna(inplace=True)


# ✅ Encode categorical features
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

x_log=df.iloc[:,2:-3]
y_log=df['Addiction_Level_cat']
scaler = StandardScaler()
x_log_scaled = scaler.fit_transform(x_log)
# ✅ Split
x_log_train, x_log_test, y_log_train, y_log_test = train_test_split(
    x_log_scaled, y_log, test_size=0.2, random_state=42, stratify=y_log
)


# In[14]:


lg=LogisticRegression()
param_grid={'C':[0.01,1,10],
           'penalty':['l1','l2'],
           'solver':['saga','liblinear']}
grid_lg=GridSearchCV(lg,param_grid,cv=5,scoring='accuracy',n_jobs=-1)
grid_lg.fit(x_log_train,y_log_train)
print(grid_lg.best_params_)
print(grid_lg.best_score_)
y_lg_pred=grid_lg.predict(x_log_test)

print(classification_report(y_log_test, y_lg_pred))
print(accuracy_score(y_log_test, y_lg_pred))


# In[15]:


rf=RandomForestClassifier()
param_grid_rf={
    'n_estimators':[100,200],
    'max_depth':[None,10,20],
    'min_samples_split':[2,5],
     'min_samples_leaf':[1,2]
    
}
grid_rf=GridSearchCV(estimator=rf,param_grid=param_grid_rf,cv=5, n_jobs=-1, verbose=1, scoring='accuracy')
grid_rf.fit(x_log_train,y_log_train)
print(grid_rf.best_params_)
print(grid_rf.best_score_)
y_rf_pred=grid_rf.predict(x_log_test)

print(classification_report(y_log_test, y_rf_pred))
print(accuracy_score(y_log_test, y_rf_pred))


# In[16]:


dtcl=DecisionTreeClassifier(random_state=42)
param_grid_dcl={
    'criterion': ['gini', 'entropy', 'log_loss'], 
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
grid_dtcl=GridSearchCV(estimator=dtcl,param_grid=param_grid_dcl,cv=5, n_jobs=-1, verbose=1, scoring='accuracy')
grid_dtcl.fit(x_log_train,y_log_train)
print(grid_dtcl.best_params_)
print(grid_dtcl.best_score_)
y_dtcl_pred=grid_dtcl.predict(x_log_test)

print(classification_report(y_log_test, y_dtcl_pred))
print(accuracy_score(y_log_test, y_dtcl_pred))


# In[17]:


knn=KNeighborsClassifier()
param_grid_knn={
   'n_neighbors': list(range(1, 31)),
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan', 'minkowski']

}
grid_knn=GridSearchCV(estimator=knn,param_grid=param_grid_knn,cv=5, n_jobs=-1, verbose=1, scoring='accuracy')
grid_knn.fit(x_log_train,y_log_train)
print(grid_knn.best_params_)
print(grid_knn.best_score_)
y_knn_pred=grid_knn.predict(x_log_test)

print(classification_report(y_log_test, y_knn_pred))
print(accuracy_score(y_log_test, y_knn_pred))


# In[18]:


x_anx=df.iloc[:,2:]
y_anx=df['Anxiety_Level']
x_anx_scaled=scaler.fit_transform(x_anx)
x_anx_train,x_anx_test,y_anx_train,y_anx_test=train_test_split(x_anx_scaled,y_anx,test_size=0.2,random_state=42)
param_grid_anx={'C':[0.01,1,10],
           'penalty':['l1','l2'],
           'solver':['saga','liblinear']}
grid_anx=GridSearchCV(lg,param_grid=param_grid_anx,cv=5,scoring='accuracy',n_jobs=-1)
grid_anx.fit(x_anx_train,y_anx_train)
print(grid_anx.best_params_)
print(grid_anx.best_score_)
y_lg_anx=grid_anx.predict(x_anx_test)

print(classification_report(y_anx_test, y_lg_anx))
print(accuracy_score(y_anx_test, y_lg_anx))


# In[19]:


from sklearn.cluster import KMeans
usage_features = [
    'Daily_Usage_Hours',
    'Apps_Used_Daily',
    'Weekend_Usage_Hours',
    'Time_on_Gaming',
    'Time_on_Education',
    'Sleep_Hours'
]

# Select and scale data
x_km = df[usage_features].copy().dropna()
scaler = StandardScaler()
xkm_sc = scaler.fit_transform(x_km)

# KMeans clustering
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(xkm_sc)

# Add clusters to df (only rows that were used)
df.loc[x_km.index, 'Phone_Usage_Cluster'] = clusters

# Summary stats per cluster
cluster_summary = df.groupby('Phone_Usage_Cluster')[usage_features].mean()
print(cluster_summary)

# Visualization
sns.pairplot(df.loc[x_km.index], hue='Phone_Usage_Cluster', vars=usage_features)
plt.suptitle("K-Means Clustering of Student Phone Usage", y=1.02)
plt.show()


# In[20]:


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Logistic Regression pipeline (with scaling)
log_reg_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression())
])

# Correct param grid (use clf__ instead of clf_)
param_grid = {
    'clf__C': [0.01, 1, 10],
    'clf__penalty': ['l1', 'l2'],
    'clf__solver': ['saga', 'liblinear']
}

# Grid search setup
grid_lg = GridSearchCV(log_reg_pipe, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_lg.fit(x_log_train, y_log_train)

# Best model and evaluation
best_log_model = grid_lg.best_estimator_
print("Best Logistic Regression Params:", grid_lg.best_params_)

# Evaluate on test set
y_log_pred = best_log_model.predict(x_log_test)
print("\nLogistic Regression Accuracy:", accuracy_score(y_log_test, y_log_pred))
print(classification_report(y_log_test, y_log_pred))

# Save best model
joblib.dump(best_log_model, "log_reg_best.pkl")


# In[21]:


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Decision Tree pipeline (with scaling)
dt_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("dcl", DecisionTreeClassifier())
])

# Parameter grid for Decision Tree
param_grid_dcl = {
    'dcl__criterion': ['gini', 'entropy', 'log_loss'], 
    'dcl__max_depth': [3, 5, 10, None],
    'dcl__min_samples_split': [2, 5, 10],
    'dcl__min_samples_leaf': [1, 2, 4]
}

# GridSearchCV
grid_dtcl = GridSearchCV(
    estimator=dt_pipe,
    param_grid=param_grid_dcl,
    cv=5,
    n_jobs=-1,
    verbose=1,
    scoring='accuracy'
)

# Fit model
grid_dtcl.fit(x_log_train, y_log_train)

# Best model
best_dtcl_model = grid_dtcl.best_estimator_
print("Best Decision Tree Params:", grid_dtcl.best_params_)

# Evaluate on test set
y_dtcl_pred = best_dtcl_model.predict(x_log_test)
print("\nDecision Tree Classification Accuracy:", accuracy_score(y_log_test, y_dtcl_pred))
print(classification_report(y_log_test, y_dtcl_pred))

# Save model
joblib.dump(best_dtcl_model, "clf_dtcl_best.pkl")


# In[22]:


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Random Forest pipeline (with scaling)
dt_pipe_rf = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier())
])

# Correct parameter grid
param_grid_rf = {
    'rf__n_estimators': [50, 100, 200],
    'rf__max_depth': [None, 2, 10],
    'rf__min_samples_split': [2, 5],
    'rf__min_samples_leaf': [1, 2]
}

# GridSearchCV
grid_rf = GridSearchCV(
    estimator=dt_pipe_rf,
    param_grid=param_grid_rf,
    cv=5,
    n_jobs=-1,
    verbose=1,
    scoring='accuracy'
)

# Fit model
grid_rf.fit(x_log_train, y_log_train)

# Best model
best_rf_model = grid_rf.best_estimator_
print("Best Random Forest Params:", grid_rf.best_params_)

# Evaluate on test set
y_rf_pred = best_rf_model.predict(x_log_test)
print("\nRandom Forest Classification Accuracy:", accuracy_score(y_log_test, y_rf_pred))
print(classification_report(y_log_test, y_rf_pred))

# Save model
joblib.dump(best_rf_model, "clf_rf_best.pkl")


# In[23]:


from sklearn.neighbors import KNeighborsClassifier

knn=KNeighborsClassifier()
# Random Forest pipeline (with scaling)
dt_pipe_knn = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])
param_grid_knn={
   'knn__n_neighbors': list(range(1, 31)),
    'knn__weights': ['uniform', 'distance'],
    'knn__metric': ['euclidean', 'manhattan', 'minkowski']

}
grid_knn=GridSearchCV(estimator=dt_pipe_knn,param_grid=param_grid_knn,cv=5, n_jobs=-1, verbose=1, scoring='accuracy')
grid_knn.fit(x_log_train,y_log_train)
print(grid_knn.best_params_)
print(grid_knn.best_score_)
# Best model
best_knn_model = grid_knn.best_estimator_
y_knn_pred=best_knn_model.predict(x_log_test)

print(classification_report(y_log_test, y_knn_pred))
print(accuracy_score(y_log_test, y_knn_pred))
joblib.dump(best_knn_model, "grid_knn.pkl")


# In[24]:


pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('kmeans', KMeans(n_clusters=3, random_state=42))
])

# Fit pipeline and predict clusters
clusters = pipeline.fit_predict(x_km)

# Assign clusters back to original DataFrame
df.loc[x_km.index, 'Phone_Usage_Cluster'] = clusters

# Save the pipeline model
joblib.dump(pipeline, 'phone_usage_kmeans_pipeline.pkl')

# Summary stats per cluster
cluster_summary = df.groupby('Phone_Usage_Cluster')[usage_features].mean()
print(cluster_summary)

# Visualization
sns.pairplot(df.loc[x_km.index], hue='Phone_Usage_Cluster', vars=usage_features)
plt.suptitle("K-Means Clustering of Student Phone Usage", y=1.02)
plt.show()


# In[25]:


from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from typing import Dict, Any
import pandas as pd
models={"logistic_reg":joblib.load("log_reg_best.pkl"),
        "Decision_tree":joblib.load("clf_dtcl_best.pkl"),
        "KNN":joblib.load("grid_knn.pkl"),
    "Random_forest":joblib.load("clf_rf_best.pkl"),
    "K_Means":joblib.load("phone_usage_kmeans_pipeline.pkl")
}
class Input(BaseModel):
  data: Dict[str,Any]
app=FastAPI(title="Phone_Addiction")
@app.post("/Logistic_Reg")
def logistic_reg(payload:Input):
  df_input=pd.DataFrame([payload.data])
  log=models["logistic_reg"].predict(df_input)[0]
  return str(log)
@app.post("/Decision_tree")
def Decision_tree(payload:Input):
  df_input=pd.DataFrame([payload.data])
  dt=models["Decision_tree"].predict(df_input)[0]
  return str(dt)
@app.post("/KNN")
def KNN(payload:Input):
  df_input=pd.DataFrame([payload.data])
  knn=models["KNN"].predict(df_input)[0]
  return str(knn)
@app.post("/Random_forest")
def Random_forest(payload:Input):
  df_input=pd.DataFrame([payload.data])
  rf=models["Random_forest"].predict(df_input)[0]
  return str(rf)
@app.post("/K_Means")
def K_Means(payload:Input):
  df_input=pd.DataFrame([payload.data])
  kmeans=models["K_Means"].predict(df_input)[0]
  return str(kmeans)

