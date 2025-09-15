import streamlit as st
import pandas as pd
import joblib

# App title
st.title("📱 Teen Mobile Addiction Prediction")

# Load models
models = {
    "Logistic Regression": joblib.load("log_reg_best.pkl"),
    "Decision Tree": joblib.load("clf_dtcl_best.pkl"),
    "KNN": joblib.load("grid_knn.pkl"),
    "Random Forest": joblib.load("clf_rf_best.pkl"),
    "KMeans": joblib.load("phone_usage_kmeans_pipeline.pkl")
}

# ✅ The full 24 features used during training (except for KMeans)
full_model_features = [
    'Daily_Usage_Hours', 'Apps_Used_Daily', 'Weekend_Usage_Hours',
    'Time_on_Social_Media', 'Time_on_Gaming', 'Time_on_Education',
    'Sleep_Hours', 'Total_Entertainment_time', 'Phone_Checks_per_Hour',
    'Gender', 'Academic_Performance_cat', 'Depression_Level_cat',
    'Age', 'Anxiety_Level', 'Academic_Performance', 'Depression_Level',
    'Phone_Checks_Per_Day', 'Addiction_Level_cat', 'Anxiety_Disorder',
    'Sleep_Disorder', 'Usage_Purpose_Education', 'Usage_Purpose_Entertainment',
    'Usage_Purpose_Social', 'Usage_Purpose_Gaming'
]

# ✅ KMeans was likely trained on a smaller feature set
kmeans_features = [
    'Daily_Usage_Hours', 'Apps_Used_Daily', 'Weekend_Usage_Hours',
    'Time_on_Gaming', 'Time_on_Education', 'Sleep_Hours'
]

# Sidebar Input
st.sidebar.header("📋 Enter Student Features")
user_input = {}
all_features = set(full_model_features + kmeans_features)  # Union of all needed features
for feature in sorted(all_features):
    user_input[feature] = st.sidebar.number_input(f"{feature}", value=0.0)

input_df = pd.DataFrame([user_input])

# Model selection
model_name = st.selectbox("Choose a model to predict with:", list(models.keys()))
model = models[model_name]

# Label mapping
labels = {
    0: "🟢 Low Addiction",
    1: "🟡 Moderate Addiction",
    2: "🔴 High Addiction"
}

# Predict
if st.button("🔍 Predict"):
    try:
        if model_name == "KMeans":
            input_to_use = input_df[kmeans_features]
        else:
            input_to_use = input_df[full_model_features]

        prediction = model.predict(input_to_use)[0]

        if model_name != "KMeans":
            readable_result = labels.get(int(prediction), f"Unknown ({prediction})")
            st.success(f"✅ Prediction: {readable_result}")

            # Show probabilities if model supports it
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_to_use)[0]
                prob_df = pd.DataFrame({
                    "Class": model.classes_,
                    "Probability": probabilities
                })
                st.subheader("📊 Prediction Probabilities")
                st.dataframe(prob_df)
                st.bar_chart(prob_df.set_index("Class"))

        else:
            st.success(f"📊 Cluster Assigned: Cluster {prediction}")

    except Exception as e:
        st.error(f"❌ Error during prediction:\n\n{e}")
