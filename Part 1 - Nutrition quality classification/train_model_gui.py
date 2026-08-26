import gradio as gr
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

import os

os.makedirs("images", exist_ok=True)

# fill missing data apply encoding for the categorical colunms
def preprocess_data(df):
	fill_data = df["water_intake_lt"].mean()
	df["water_intake_lt"].fillna(fill_data, inplace = True)
	fill_data = df["sleep_hours"].mean()
	df["sleep_hours"].fillna(fill_data, inplace = True)
	fill_data = df["body_mass_index"].mean()
	df["body_mass_index"].fillna(fill_data, inplace = True)

	df["gender"] = LabelEncoder().fit_transform(df["gender"])
	df["smoker"] = df["smoker"].astype(int)
	df = pd.get_dummies(df, columns=["diet_type"], drop_first=True)
	return df
	
# 3 performance indicators (confusion matrix, feature importance, scores)
def create_confusion_matrix(y_test, y_pred):
	cm = confusion_matrix(y_test, y_pred)
	plt.figure(figsize=(6, 5))
	sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
	plt.title("Confusion matrix - Random Forest")
	plt.xlabel("Predictions")
	plt.ylabel("Ground truth")
	plt.savefig("images/confusion_matrix.png")
	#plt.show()
	plt.close()

def create_feature_importance(model, X_train):
	importance = model.feature_importances_
	features = X_train.columns

	importance_df = pd.DataFrame({"Feature": features, "Importance": importance})
	plt.figure(figsize=(10, 6))
	sns.barplot(data=importance_df, x="Importance", y="Feature")
	plt.title("Feature Importance Random Forest")
	plt.savefig("images/feature_importance.png")
	#plt.show()
	plt.close()

def performance_analysis(model, X_train, y_test, y_pred):
	print("Model performance parameters:")
	print("Accuracy:", accuracy_score(y_test, y_pred))
	print("Precision:", precision_score(y_test, y_pred))
	print("Recall:", recall_score(y_test, y_pred))
	print("F1-score:", f1_score(y_test, y_pred))

	create_confusion_matrix(y_test, y_pred)
	create_feature_importance(model, X_train)
	
# creating and launching the GUI, arranging user input
def create_gui(X_train_columns, model):
	def predict_nutrition(
		age, gender, daily_calories, sugar_intake_gr, water_intake_lt,
		smoker, fast_food_meals_per_week, fruit_servings_per_day,
		vegetable_servings_per_day, exercise_hours_per_week, sleep_hours,
		body_mass_index, diet_type
		):
		user_input = {
			'age': age,
			'gender': gender,
			'daily_calories': daily_calories,
			'sugar_intake_gr': sugar_intake_gr,
			'water_intake_lt': water_intake_lt,
			'smoker': smoker,
			'fast_food_meals_per_week': fast_food_meals_per_week,
			'fruit_servings_per_day': fruit_servings_per_day,
			'vegetable_servings_per_day': vegetable_servings_per_day,
			'exercise_hours_per_week': exercise_hours_per_week,
			'sleep_hours': sleep_hours,
			'body_mass_index': body_mass_index,
			'diet_type': diet_type
		}

		user_input_df = pd.DataFrame([user_input])
		user_input_df = preprocess_data(user_input_df)

		for col in X_train_columns:
			if col not in user_input_df.columns:
				user_input_df[col] = 0
		user_input_df = user_input_df[X_train_columns]

		prediction = model.predict(user_input_df)[0]
		return f"Prediction: {'Healthy' if prediction == 1 else 'Unhealthy'}"

	gui = gr.Interface(
		fn=predict_nutrition,
		inputs=[
			gr.Number(label='Age'),
			gr.Dropdown(['Male', 'Female'], label='Gender'),
			gr.Number(label='Daily calories'),
			gr.Number(label='Sugar intake (g)'),
			gr.Number(label='Water intake (l)'),
			gr.Checkbox(label='Smoker'),
			gr.Number(label='Fast-food meals/week'),
			gr.Number(label='Fruit servings/day'),
			gr.Number(label='Vegetable servings/day'),
			gr.Number(label='Exercise hours/week'),
			gr.Number(label='Sleep hours/night'),
			gr.Number(label='Body mass index (BMI)'),
			gr.Dropdown(['Balanced', 'High-protein', 'Vegetarian', 'Vegan', 'Fast-food-heavy'], label='Diet type')
		],
		outputs="text",
		title="Nutrition Quality Predictor",
		description="Introduce details about one's nutrition and lifestyle in order to estimate whether it is rather healthy or unhealthy")

	gui.launch(share=True)

def main():
	# create final structure of the datasets
	train_df = pd.read_csv('train.csv')
	test_df = pd.read_csv('test.csv')

	X_train = train_df.drop(columns=["id", "nutrition_quality"])
	y_train = train_df["nutrition_quality"]

	X_test = test_df.drop(columns=["id", "nutrition_quality"])
	y_test = test_df["nutrition_quality"]

	X_train = preprocess_data(X_train)
	X_test = preprocess_data(X_test)

	# train the model with RFC, print performance, launch GUI
	model = RandomForestClassifier(random_state=42)
	model.fit(X_train, y_train)

	y_pred = model.predict(X_test)
	performance_analysis(model, X_train, y_test, y_pred)
	
	create_gui(X_train.columns, model)

if __name__ == "__main__":
	main()