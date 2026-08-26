# Part 1 - Nutrtition Quality Classification

## 1. Introduction
The subject of this project is training a simple machine learning model to detect whether someone's nutrition quality is healthy or unhealthy, based on a few details about one's lifestyle and food habits.

The method used is **classification**, binary classification to be exact, on a **RandomForestClassifier** model, a combination widely used when choosing between Yes/No, True/False etc. cases. Here, based on around 15 fields (details) about one's habits, the model should predict accurately if the nutritional quality is positive or negative (healhy or unhealthy lifestyle).

The project is organized into multiple files:
*   `generate_dataset.py` - synthetically generates and splits the dataset into `train.csv` and `test.csv` 
*   `exploratory_data_analysis.py` - creates all the EDA tasks, generates all graphs, plots, tables and prints missing values and statistics information. Plots are not showed as they are not printed there, but they are included (`plt.show()` can be uncommented if needed)
*   `train_model_gui.py` - contains the code for the model training and also the Gradio graphical interface to be generated when running (public URL provided and easily accessible).
*   `train.csv`, `test.csv` - the two split model datasets
*   `/Images` folder where all plots and output-printed info are showed. Only some are inserted in this `README_p1.pdf` documentation.

## 2. The dataset

The dataset is syntethically generated using `numpy` and contains dietary and lifestyle features, plus some physical information (age, gender, calorie intake, sugar and water consumption, exercise, sleep hours, BMI and a general diet type).

The classification threshold chosen was 0.4, so that around 40% of the instances should be labeled as **unhealthy** and around 60%, **healthy**. 

Some missing data and a random noise was added so that the results seem realistic and quite balanced and the training flows smoothly.

## 3. Exploratory Dataset Analysis

In the following EDA, some techincal aspects and overall model performance are discussed.

### 3.1. Histograms (variable analysis):

<p float="left">
  <img src="./Images/train_hist_age.png" width="45%">
  <img src="./Images/train_hist_daily_calories.png" width="45%">
</p>

<p float="left">
  <img src="./Images/train_hist_fruit_servings_per_day.png" width="45%">
  <img src="./Images/train_hist_exercise_hours_per_week.png" width="45%">
</p>

<p float="left">
  <img src="./Images/train_countplot_diet_type.png" width="45%">
  <img src="./Images/train_countplot_smoker.png" width="45%">
</p>

The histograms and countplots generated show that when creating the dataset using `np.random.normal`, the distribution for the numerical columns is close to the normal distribution (see the Gaussian Curve-like shape in  most of the histograms).

As for countplots, the precentages requested when generating with `np.random.choice` are visible.

### 3.2. Outlier detection (numerical variables)

<p float="left">
  <img src="./Images/train_boxplot_age.png" width="45%">
  <img src="./Images/train_boxplot_exercise_hours_per_week.png" width="45%">
</p>

<p float="left">
  <img src="./Images/train_boxplot_daily_calories.png" width="45%">
  <img src="./Images/test_boxplot_vegetable_servings_per_day.png" width="45%">
</p>

The boxplots highlight the presence of several outliers in columns such as `daily_calories` and `exercise_hours_per_week`. They are expected as the dataset attempts to simulate realistic human behaviour.

### 3.3. Correlations (heatmap)

<p align="center">
  <img src="./Images/heatmap_train.png" width="80%">
</p>

The heatmaps show that there are positive correlations observed between the target variable and `exercise_hours_per_week`, `fruit_servings_per_day`, `vegetable_servings_per_day`, `water_intake_lt` - which was expected as from the score formula (and common sense), they should contribute positively.

Negative correlations, on the other hand, are visible for `sugar_intake_gr`, `fast_food_meals_per_week`, `smoker` which are exactly the factors that reduce the health score considered.

### 3.4. Target variable relation

<p float="left">
  <img src="./Images/train_violinplot_age.png" width="45%">
  <img src="./Images/train_violinplot_daily_calories.png" width="45%">
</p>

The violin plots provide a clearer overview on how numerical variables differ depending on the overall output (healthy/unhealthy).

The two images show a contrast beteween variable importance - age is not very relevant for the final outcome as you can be healthy or unhealthy at any age, whereas daily calorie intake shapes the healthy/unhealthy result much more - unless someone consumes ~2000 kcal +/- 500 kcal, it will definitely be considered rather unhealthy.

### 3.5. The model and its performance
The model used is `RandomForestClassifier`, an ensemble learning model, because it is a reliable asset, widely used for classification problems in ML on tabular datasets, with great performance on **binary classification**.

It performs well on mixed numerical and categorical data, handles noisy data quite well and is robust to outliers, as it has been shown based on previous boxplots and violin plots, and as the confusion matrix below highlights.

### 3.5.1. Performance scores:
* Accuracy:
  * **0.956** - a 95.6% accuracy rate shows that the model classifies correctly a great amount of instances, almost all of them. It is a good starting point so that about any user input should be classified correctly.

* Precision:
  * **0.9633** - a 96.33% precision score means that when the model predicts *healthy*, it is usually right.
* Recall:
  * **0.9633** - another 96.33% score proving that the model successfully identifies most of the truly healthy instances of the dataset.
* F1-score:
  * **0.9633** - since F1 is the balance between *Precision* and *Recall*, it is of course, 96.33%.


There performance indicators show, overall, that the model can learn the patterns and relationships effectively, without much data manipulation or preprocessing. Just a mean-fill-in for the missing values and a simple encoding and, as a mean, around 1900/2000 entries should be classified correctly (the 1500 to train on and the 500 to test on).

For the graphs, I used:
### 3.5.2.  Confusion matrix
<p align="center">
  <img src="./Images/confusion_matrix.png" width="80%">
</p>

The confusion matrix above highlights even better the afore mentioned, the fact that the model's accuracy is ~95%. As we can see:
* When a lifestyle is **unhealthy (0)**:
  * in 189 cases out of 200, it predicts correctly (0-0)
  * in 11 cases, it is wrong (0-1)
  * This generally means that the model does **not** struggle in detecting the lifestyle and nutrition, keeping that ~5% to 100% from the accuracy score
* When a lifestyle is **healthy (1)**:
  * in 289 cases out of 300, it predicts correctly (1-1)
  * in 11 cases, it is wrong (1-0)
  * The same as for the unhealthy case, the model does not struggle and has an even lower percentage of failure in this case (~3.66%)

###  3.5.3.  Feature importance
<p align="center">
  <img src="./Images/feature_importance.png" width="80%">
</p>

The feature important graph reflects exactly the synthetically-generated formula for the score during the dataset generation, that determines the healthy/unhealthy output. 

```python
score = 0 - 0.03 * sugar_intake_gr - 0.9 * fast_food_meals_per_week - 0.08 * abs(daily_calories - 2200) + 1.2 * water_intake_lt + 1.1 *  fruit_servings_per_day + 1.2 * vegetable_servings_per_day + 0.7 * exercise_hours_per_week + 0.6 * sleep_hours - 0.5 * abs(body_mass_index - 22)
```
The variables with a strong contribution to the nutrition score, both positively (like `water_intake` or `fruit/veggies_consumption`) and negatively (such as `sugar_intake` or `fast_food_meals`) were identified by the model as the most important predictive features.

## 4. Gradio GUI
The Gradio GUI gives the user the possibility to insert information about all 13 fields of the dataset, with *insert*, *dropdown* and *checkbox* fields to fill in.

<p align="center">
  <img src="./Images/gradio gui.png" width="80%">
</p>

## 5. Usage
The code is available in this repository, and runnable as follows:

### 1. Create the virtual environment
For Linux, WSL, macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

For Windows:
```powershell
.\venv\Scripts\activate
```

### 2. Install the required dependencies
**You will need to have the virtual environment `venv` activated from now on.*

You can do this manually:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn gradio
```
or by using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

### 3. Generate the datasets
```bash
python generate_dataset.py
```

This will automatically create `train.csv` and `test.csv`. The files in this repository are an example and were used for determining metrics and performance.

### 4. Run the EDA
```bash
python exploratory_dataset_analysis.py
```

This performs the data preprocessing and generates all plots in the `images/` folder. You can uncomment `plt.show()` if you want any of the plots shown in the console.

### 5. Train the model and launch the interface
```bash
python train_model_gui.py
```

This trains the model using `train.csv`, evaluates it on `test.csv`, displays the performance metrics and generates some plots in the `images/` folder.

Finally, the Gradio interface is generated and a URL appears in the console. To access the GUI in browser, `Ctrl+Click` and a tab should open for you to insert all required info and use the app.
