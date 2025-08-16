import pandas as pd
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import random

# Reading the data
df_w = pd.read_csv('./winequality-white.csv', delimiter = ';')
#df_w['class'] = 1

# Classifying the data into training and testing
df_w_train_x,  df_w_test_x, df_w_train_y, df_w_test_y = train_test_split(df_w.drop(columns=['quality'], axis=1), df_w['quality'], test_size=0.2, random_state=10)

# Defining the standardscaler to standardize our data
scaler = StandardScaler()

# Standardizing our training data
scaler.fit(df_w_train_x)
df_w_train_x = pd.DataFrame(scaler.transform(df_w_train_x), columns = df_w_train_x.columns)

# Standardizing our testing data
scaler.fit(df_w_test_x)
df_w_test_x = pd.DataFrame(scaler.transform(df_w_test_x), columns = df_w_test_x.columns)

# Loading the model
model = joblib.load('./svr_model.pkl')

# Training the model
model.fit(df_w_train_x, df_w_train_y)

# Function to make predictions
def predict(input_data):

    # Saving data as dataframe
    input_data = pd.DataFrame(input_data, index=[0])

    # Make predictions
    prediction = model.predict(input_data)
    return prediction[0]

# Streamlit
def main():
    st.title("SVR with RBF Kernel") # Defining the title

    # sliders for Acidity and Citrus values
    acidity = st.slider("Acidity", float(df_w_test_x['fixed acidity'].min()), float(df_w_test_x['fixed acidity'].max()), float(df_w_test_x['fixed acidity'].mean()))
    citrus = st.slider("Citrus", float(df_w_test_x['citric acid'].min()), float(df_w_test_x['citric acid'].max()), float(df_w_test_x['citric acid'].mean()))
   

    # Create a dictionary with the input values
    input_data = {}

    # Defining the features
    remaining = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']

    for col in remaining:   # Storing the value of the features in a dictionary
        if col == 'fixed acidity':
            input_data[col] = acidity
        elif col == 'citric acid':
            input_data[col] = citrus
        else:
            input_data[col] = random.uniform(df_w_test_x[col].min(),df_w_test_x[col].max())

    # Make predictions
    if st.button("Predict"):
        prediction = predict(input_data)
        st.write(f"Predicted value: {prediction.round()}")  # Displaying the predicted value

if __name__ == "__main__":
    main()