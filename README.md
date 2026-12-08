\# SmartMove — Human Activity Recognition



\## 1. Project Overview



SmartMove is a Machine Learning project designed to recognize human physical activities using smartphone sensor data.



The system analyzes features extracted from accelerometer and gyroscope signals to classify six types of human activities.



\## 2. Activities Recognized



The model recognizes six activities:



\- WALKING

\- WALKING\_UPSTAIRS

\- WALKING\_DOWNSTAIRS

\- SITTING

\- STANDING

\- LAYING



\## 3. Dataset



This project uses the UCI Human Activity Recognition (HAR) dataset.



The dataset contains:

\- 10,299 observations in total (training and test sets).

\- 561 extracted features per observation.

\- 6 activity classes.

\- Data collected from 30 participants.



\## 4. Technologies Used



\- Python

\- Pandas and NumPy

\- Matplotlib and Seaborn

\- Scikit-learn

\- Jupyter Notebook

\- Streamlit

\- Joblib



\## 5. Project Workflow



The project follows these main steps:



1\. Data loading and preparation.

2\. Exploratory Data Analysis (EDA).

3\. Data visualization and analysis.

4\. Machine Learning model comparison.

5\. Model optimization using GridSearchCV.

6\. Final model evaluation.

7\. Model saving.

8\. Development of a Streamlit web application.



\## 6. Machine Learning Models



Four classification algorithms were compared:



\- K-Nearest Neighbors (KNN)

\- Logistic Regression

\- Random Forest

\- Support Vector Machine (SVM)



GroupKFold cross-validation was used to evaluate the models while separating participants between folds.



Logistic Regression achieved the best cross-validation performance after hyperparameter optimization.



\*\*Best parameter:\*\* C = 0.1



\## 7. Final Results



The optimized Logistic Regression model achieved the following results on the test dataset:



| Metric | Result |

|---|---:|

| Accuracy | 94.98% |

| Macro F1-score | 95.00% |



The confusion matrix showed that some errors occurred mainly between SITTING and STANDING, and between certain walking activities.



\## 8. Streamlit Application



A web application was developed using Streamlit.



It allows users to upload a CSV file containing the 561 required features and obtain activity predictions using the trained Machine Learning model.



\## 9. Project Structure



```text

SmartMove/

│

├── data/

│   └── raw/

│       └── UCI HAR Dataset/

│

├── models/

│   └── smartmove\_model.joblib

│

├── notebooks/

│   └── SmartMove\_Analysis.ipynb

│

├── app.py

├── requirements.txt

├── sample\_smartmove.csv

└── README.md

```



\## 10. Installation and Execution



\### Install dependencies



```powershell

.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt

```



\### Run the Streamlit application



```powershell

.\\.venv\\Scripts\\python.exe -m streamlit run app.py

```



Then open the local URL displayed in the terminal.



\## 11. Conclusion



SmartMove demonstrates how Machine Learning can be used to recognize human activities from smartphone sensor data.



The optimized model achieved approximately 95% accuracy on the test dataset, and the Streamlit application provides a simple interface for testing predictions.

