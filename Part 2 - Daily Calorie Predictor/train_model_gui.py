import gradio as gr
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import os

os.makedirs("images", exist_ok=True)

def preprocess_data(df):
	fill_data = df["age"].mean()
	df["age"] = df["age"].fillna(fill_data)
	fill_data = df["weight_kg"].mean()
	df["weight_kg"] = df["weight_kg"].fillna(fill_data)
	fill_data = df["exercise_hours_per_week"].mean()
	df["exercise_hours_per_week"] = df["exercise_hours_per_week"].fillna(fill_data)

	df["gender"] = LabelEncoder().fit_transform(df["gender"])
	df = pd.get_dummies(df, columns=["activity_level"], drop_first=True)
	return df

def create_error_plot(y_test, y_pred):
	errors = y_test - y_pred

	plt.figure(figsize=(8, 5))
	sns.scatterplot(x=y_pred, y=errors)
	plt.axhline(0)

	plt.title("Prediction Errors - Linear Regression")
	plt.xlabel("Predicted Daily Calories")
	plt.ylabel("Prediction Error")
	plt.savefig("images/error_plot.png")
	plt.close()


def performance_analysis(model, X_train, y_test, y_pred):
	print("Model performance parameters:")
	print("RMSE (Root Mean Squared Error):", np.sqrt(mean_squared_error(y_test, y_pred)))
	print("MAE (Mean Absolute Error):", mean_absolute_error(y_test, y_pred))
	print("R^2 Score:", r2_score(y_test, y_pred))
	
	create_error_plot(y_test, y_pred)

# creating and launching the GUI, arranging user input
def create_gui(X_train_columns, model):
	def predict_nutrition(
		age, gender, weight_kg, height_cm, exercise_hours_per_week, 
		activity_level
		):
		user_input = {
			'age': age,
			'gender': gender,
			'weight_kg': weight_kg,
			'height_cm': height_cm,
			'exercise_hours_per_week': exercise_hours_per_week,
			'activity_level': activity_level,
		}

		user_input_df = pd.DataFrame([user_input])
		user_input_df = preprocess_data(user_input_df)

		for col in X_train_columns:
			if col not in user_input_df.columns:
				user_input_df[col] = 0
		user_input_df = user_input_df[X_train_columns]

		prediction = model.predict(user_input_df)[0]
		return f"Estimated daily calorie needs: {prediction:.0f} kcal"

	gui = gr.Interface(
		fn=predict_nutrition,
		inputs=[
			gr.Number(label='Age'),
			gr.Dropdown(['Male', 'Female'], label='Gender'),
			gr.Number(label='Weight (kg)'),
			gr.Number(label='Height (cm)'),
			gr.Number(label='Exercise hours/week'),
			gr.Dropdown(['Low', 'Moderate', 'High'], label='Activity Level')
		],
		outputs="text",
		title="Daily Calories Calculator",
		description="Introduce details about one's physique and activity level to estimate their daily calorie requirements")

	gui.launch(share=True)

def main():
	# create final structure of the datasets
	train_df = pd.read_csv('train.csv')
	test_df = pd.read_csv('test.csv')

	X_train = train_df.drop(columns=["id", "daily_calories"])
	y_train = train_df["daily_calories"]

	X_test = test_df.drop(columns=["id", "daily_calories"])
	y_test = test_df["daily_calories"]

	X_train = preprocess_data(X_train)
	X_test = preprocess_data(X_test)

	# train the model with LinReg, print performance, launch GUI
	model = LinearRegression()
	model.fit(X_train, y_train)

	y_pred = model.predict(X_test)
	performance_analysis(model, X_train, y_test, y_pred)
	
	create_gui(X_train.columns, model)

if __name__ == "__main__":
	main()