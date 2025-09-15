#!/usr/bin/env python
# coding: utf-8

# In[1]:


from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any
import pandas as pd
import joblib

# Load models once
models = {
    "logistic_reg": joblib.load("log_reg_best.pkl"),
    "Decision_tree": joblib.load("clf_dtcl_best.pkl"),
    "KNN": joblib.load("grid_knn.pkl"),
    "Random_forest": joblib.load("clf_rf_best.pkl"),
    "K_Means": joblib.load("phone_usage_kmeans_pipeline.pkl")
}

# Generic input schema
class Input(BaseModel):
    data: Dict[str, Any]

app = FastAPI(title="Phone_Addiction_API")

# Endpoints
@app.post("/Logistic_Reg")
def logistic_reg(payload: Input):
    df_input = pd.DataFrame([payload.data])
    log = models["logistic_reg"].predict(df_input)[0]
    return {"prediction": str(log)}

@app.post("/Decision_tree")
def decision_tree(payload: Input):
    df_input = pd.DataFrame([payload.data])
    dt = models["Decision_tree"].predict(df_input)[0]
    return {"prediction": str(dt)}

@app.post("/KNN")
def knn(payload: Input):
    df_input = pd.DataFrame([payload.data])
    knn_pred = models["KNN"].predict(df_input)[0]
    return {"prediction": str(knn_pred)}

@app.post("/Random_forest")
def random_forest(payload: Input):
    df_input = pd.DataFrame([payload.data])
    rf = models["Random_forest"].predict(df_input)[0]
    return {"prediction": str(rf)}

@app.post("/K_Means")
def k_means(payload: Input):
    df_input = pd.DataFrame([payload.data])
    km = models["K_Means"].predict(df_input)[0]
    return {"prediction": str(km)}

if __name__ == "__main__":
    print("This script is only for API, run via uvicorn.")

