import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split

from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import LabelEncoder

st.set_option("deprecation.showPyplotGlobalUse", False)
import warnings
warnings.filterwarnings("ignore")

def load_dataset(Data):
    if Data == "Iris":
        return datasets.load_iris()
    elif Data == "Wine":
        return datasets.load_wine()
    elif Data == "Breast Cancer":
        return datasets.load_breast_cancer()
    elif Data == "Diabetes":
        return datasets.load_diabetes()
    elif Data == "Digits":
        return datasets.load_digits()
    elif Data == "Salary":
        return pd.read_csv("Dataset/Salary_dataset.csv")
    elif Data == "Naive Bayes Classification":
        return pd.read_csv("Dataset/Naive-Bayes-Classification-Data.csv")
    elif Data == "Heart Disease Classification":
        return pd.read_csv("Dataset/Updated_heart_prediction.csv")
    elif Data == "Titanic":
        return pd.read_csv("Dataset/Preprocessed Titanic Dataset.csv")
    else:
        return pd.read_csv("Dataset/car_evaluation.csv")

def Input_output(data, data_name):
    if data_name == "Salary":
        X, Y = data["YearsExperience"].to_numpy().reshape(-1, 1), data["Salary"].to_numpy().reshape(-1, 1)
    elif data_name == "Naive Bayes Classification":
        X, Y = data.drop("diabetes", axis=1), data["diabetes"]
    elif data_name == "Heart Disease Classification":
        X, Y = data.drop("output", axis=1), data["output"]
    elif data_name == "Titanic":
        X, Y = data.drop(columns=["survived", "home.dest", "last_name", "first_name", "title"], axis=1), data["survived"]
    elif data_name == "Car Evaluation":
        df = data
        le = LabelEncoder()
        func = lambda i: le.fit(df[i]).transform(df[i])
        for i in df.columns:
            df[i] = func(i)
        X, Y = df.drop(["unacc"], axis=1), df["unacc"]
    else:
        X = data.data
        Y = data.target
    return X, Y

def add_parameter_classifier_general(algorithm):
    params = dict()
    if algorithm == "SVM":
        c_regular = st.sidebar.slider("C (Regularization)", 0.01, 10.0)
        kernel_custom = st.sidebar.selectbox("Kernel", ("linear", "poly", "rbf", "sigmoid"))
        params["C"] = c_regular
        params["kernel"] = kernel_custom
    elif algorithm == "KNN":
        k_n = st.sidebar.slider("Number of Neighbors (K)", 1, 20)
        params["K"] = k_n
        weights_custom = st.sidebar.selectbox("Weights", ("uniform", "distance"))
        params["weights"] = weights_custom
    elif algorithm == "Naive Bayes":
        st.sidebar.info("This is a simple Algorithm. It doesn't have Parameters for Hyper-tuning.")
    elif algorithm == "Decision Tree":
        max_depth = st.sidebar.slider("Max Depth", 2, 17)
        criterion = st.sidebar.selectbox("Criterion", ("gini", "entropy"))
        splitter = st.sidebar.selectbox("Splitter", ("best", "random"))
        params["max_depth"] = max_depth
        params["criterion"] = criterion
        params["splitter"] = splitter
        try:
            random = st.sidebar.text_input("Enter Random State")
            params["random_state"] = int(random)
        except:
            params["random_state"] = 4567
    elif algorithm == "Random Forest":
        max_depth = st.sidebar.slider("Max Depth", 2, 17)
        n_estimators = st.sidebar.slider("Number of Estimators", 1, 90)
        criterion = st.sidebar.selectbox("Criterion", ("gini", "entropy", "log_loss"))
        params["max_depth"] = max_depth
        params["n_estimators"] = n_estimators
        params["criterion"] = criterion
        try:
            random = st.sidebar.text_input("Enter Random State")
            params["random_state"] = int(random)
        except:
            params["random_state"] = 4567
    else:
        c_regular = st.sidebar.slider("C (Regularization)", 0.01, 10.0)
        params["C"] = c_regular
        fit_intercept = st.sidebar.selectbox("Fit Intercept", ("True", "False"))
        params["fit_intercept"] = bool(fit_intercept)
        penalty = st.sidebar.selectbox("Penalty", ("l2", None))
        params["penalty"] = penalty
        n_jobs = st.sidebar.selectbox("Number of Jobs", (None, -1))
        params["n_jobs"] = n_jobs
    return params

def add_parameter_regressor(algorithm):
    params = dict()
    if algorithm == "Decision Tree":
        max_depth = st.sidebar.slider("Max Depth", 2, 17)
        criterion = st.sidebar.selectbox("Criterion", ("absolute_error", "squared_error", "poisson", "friedman_mse"))
        splitter = st.sidebar.selectbox("Splitter", ("best", "random"))
        params["max_depth"] = max_depth
        params["criterion"] = criterion
        params["splitter"] = splitter
        try:
            random = st.sidebar.text_input("Enter Random State")
            params["random_state"] = int(random)
        except:
            params["random_state"] = 4567
    elif algorithm == "Linear Regression":
        fit_intercept = st.sidebar.selectbox("Fit Intercept", ("True", "False"))
        params["fit_intercept"] = bool(fit_intercept)
        n_jobs = st.sidebar.selectbox("Number of Jobs", (None, -1))
        params["n_jobs"] = n_jobs
    else:
        max_depth = st.sidebar.slider("Max Depth", 2, 17)
        n_estimators = st.sidebar.slider("Number of Estimators", 1, 90)
        criterion = st.sidebar.selectbox("Criterion", ("absolute_error", "squared_error", "poisson", "friedman_mse"))
        params["max_depth"] = max_depth
        params["n_estimators"] = n_estimators
        params["criterion"] = criterion
        try:
            random = st.sidebar.text_input("Enter Random State")
            params["random_state"] = int(random)
        except:
            params["random_state"] = 4567
    return params

def model_classifier(algorithm, params):
    if algorithm == "KNN":
        return KNeighborsClassifier(n_neighbors=params["K"], weights=params["weights"])
    elif algorithm == "SVM":
        return SVC(C=params["C"], kernel=params["kernel"])
    elif algorithm == "Decision Tree":
        return DecisionTreeClassifier(criterion=params["criterion"], splitter=params["splitter"], random_state=params["random_state"])
    elif algorithm == "Naive Bayes":
        return GaussianNB()
    elif algorithm == "Random Forest":
        return RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"], criterion=params["criterion"], random_state=params["random_state"])
    elif algorithm == "Linear Regression":
        return LinearRegression(fit_intercept=params["fit_intercept"], n_jobs=params["n_jobs"])
    else:
        return LogisticRegression(fit_intercept=params["fit_intercept"], penalty=params["penalty"], C=params["C"], n_jobs=params["n_jobs"])

def model_regressor(algorithm, params):
    if algorithm == "KNN":
        return KNeighborsRegressor(n_neighbors=params["K"], weights=params["weights"])
    elif algorithm == "SVM":
        return SVR(C=params["C"], kernel=params["kernel"])
    elif algorithm == "Decision Tree":
        return DecisionTreeRegressor(criterion=params["criterion"], splitter=params["splitter"], random_state=params["random_state"])
    elif algorithm == "Random Forest":
        return RandomForestRegressor(n_estimators=params["n_estimators"], max_depth=params["max_depth"], criterion=params["criterion"], random_state=params["random_state"])
    else:
        return LinearRegression(fit_intercept=params["fit_intercept"], n_jobs=params["n_jobs"])

def info(data_name, algorithm, algorithm_type, data, X, Y):
    if data_name not in ["Diabetes", "Salary", "Naive Bayes Classification", "Car Evaluation", "Heart Disease Classification", "Titanic"]:
        st.write(f"## Classification {data_name} Dataset")
        st.write(f'Algorithm is : {algorithm + " " + algorithm_type}')
        st.write("Shape of Dataset is: ", X.shape)
        st.write("Number of classes: ", len(np.unique(Y)))
        df = pd.DataFrame({"Target Value": list(np.unique(Y)), "Target Name": data.target_names})
        st.markdown(df.to_markdown(index=False), unsafe_allow_html=True)
    elif data_name == "Diabetes" or data_name == "Salary":
        st.write(f"## Regression {data_name} Dataset")
        st.write(f'Algorithm is : {algorithm + " " + algorithm_type}')
        st.write("Shape of Dataset is: ", X.shape)
    elif data_name in ["Naive Bayes Classification", "Heart Disease Classification", "Titanic"]:
        st.write(f"## Classification {data_name} Dataset")
        st.write(f'Algorithm is : {algorithm + " " + algorithm_type}')
        st.write("Shape of Dataset is: ", X.shape)
        st.write("Number of classes: ", len(np.unique(Y)))
        names_map = {
            "Naive Bayes Classification": ["Not Diabetic", "Diabetic"],
            "Heart Disease Classification": ["Less Chance Of Heart Attack", "High Chance Of Heart Attack"],
            "Titanic": ["Not Survived", "Survived"]
        }
        df = pd.DataFrame({"Target Value": list(np.unique(Y)), "Target Name": names_map[data_name]})
        st.markdown(df.to_markdown(index=False), unsafe_allow_html=True)
    else:
        st.write(f"## Classification {data_name} Dataset")
        st.write(f"Algorithm is : {algorithm}")
        st.write("Shape of Dataset is: ", X.shape)
        st.write("Number of classes: ", len(np.unique(Y)))
        df = pd.DataFrame({"Target Value": list(np.unique(Y)), "Target Name": ["Unacceptable", "Acceptable", "Good Condition", "Very Good Condition"]})
        st.markdown(df.to_markdown(index=False), unsafe_allow_html=True)

def pca_plot(data_name, X):
    if data_name != "Salary":
        pca = PCA(2)
        X = pca.fit_transform(X)
    return X

def choice_classifier(data, data_name, X, Y):
    if data_name == "Diabetes":
        plt.scatter(X[:, 0], X[:, 1], c=Y, cmap="viridis", alpha=0.8)
        plt.colorbar()
    elif data_name == "Digits":
        colors = ["purple","green","yellow","red","black","cyan","pink","magenta","grey","teal"]
        sns.scatterplot(x=X[:,0], y=X[:,1], hue=Y, palette=sns.color_palette(colors), alpha=0.4)
        plt.legend(data.target_names, shadow=True)
    elif data_name == "Salary":
        sns.scatterplot(x=data["YearsExperience"], y=data["Salary"], data=data)
    elif data_name == "Naive Bayes Classification":
        colors = ["purple","green"]
        sns.scatterplot(x=data["glucose"], y=data["bloodpressure"], data=data, hue=Y, palette=sns.color_palette(colors), alpha=0.4)
        plt.legend(shadow=True)
    else:
        colors = ["purple","green","yellow","red"]
        sns.scatterplot(x=X[:,0], y=X[:,1], hue=Y, palette=sns.color_palette(colors), alpha=0.4)
        plt.legend(shadow=True)

def choice_regressor(X, x_test, predict, data, data_name, Y, fig):
    if data_name == "Diabetes":
        plt.scatter(X[:,0], Y, c=Y, cmap="viridis", alpha=0.4)
        plt.plot(x_test, predict, color="red")
        plt.legend(["Actual Values", "Best Line or General formula"])
        plt.colorbar()
    elif data_name == "Digits":
        colors = ["purple","green","yellow","red","black","cyan","pink","magenta","grey","teal"]
        sns.scatterplot(x=X[:,0], y=X[:,1], hue=Y, palette=sns.color_palette(colors), alpha=0.4)
        plt.plot(x_test, predict, color="red")
        plt.legend(data.target_names, shadow=True)
    elif data_name == "Salary":
        sns.scatterplot(x=data["YearsExperience"], y=data["Salary"], data=data)
        plt.plot(x_test, predict, color="red")
        plt.legend(["Actual Values", "Best Line or General formula"])
    else:
        plt.scatter(X[:,0], X[:,1], c=Y, alpha=0.4)
        plt.plot(x_test, predict, color="red")
        plt.legend(["Actual Values", "Best Line or General formula"])
    return fig

def data_model_description(algorithm, algorithm_type, data_name, data, X, Y):
    info(data_name, algorithm, algorithm_type, data, X, Y)
    if (algorithm_type=="Regressor") and (algorithm in ["Decision Tree", "Random Forest", "Linear Regression"]):
        params = add_parameter_regressor(algorithm)
    else:
        params = add_parameter_classifier_general(algorithm)
    algo_model = model_regressor(algorithm, params) if algorithm_type=="Regressor" else model_classifier(algorithm, params)
    x_train, x_test, y_train, y_test = train_test_split(X, Y, train_size=0.8)
    algo_model.fit(x_train, y_train)
    fig = plt.figure()
    predict = algo_model.predict(x_test)
    X = pca_plot(data_name, X)
    if algorithm_type=="Regressor":
        fig = choice_regressor(X, x_test, predict, data, data_name, Y, fig)
    else:
        fig = choice_classifier(data, data_name, X, Y)
    if data_name not in ["Salary", "Naive Bayes Classification"]:
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
    if data_name=="Naive Bayes Classification" and algorithm_type=="Regressor":
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
    st.pyplot(fig)
    if algorithm!="Linear Regression" and algorithm_type!="Regressor":
        st.write("Training Accuracy is:", algo_model.score(x_train, y_train)*100)
        st.write("Testing Accuracy is:", accuracy_score(y_test, predict)*100)
    else:
        st.write("Mean Squared error is:", mean_squared_error(y_test, predict))
        st.write("Mean Absolute error is:", mean_absolute_error(y_test, predict))

def display_background_image(url, opacity):
    st.markdown(
        f"""
        <style>
            body {{
                background: url('{url}') no-repeat center center fixed;
                background-size: cover;
                opacity: {opacity};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )

def evaluate_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

def evaluate_classification(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    return acc, precision, recall, f1

def compare_models(models, X_train, X_test, y_train, y_test, task="classification"):
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        if task == "regression":
            train_scores = evaluate_regression(y_train, y_train_pred)
            test_scores = evaluate_regression(y_test, y_test_pred)

            results[name] = {
                "Train_RMSE": train_scores[1], "Train_R2": train_scores[2], "Train_MAE": train_scores[0],
                "Test_RMSE": test_scores[1], "Test_R2": test_scores[2], "Test_MAE": test_scores[0]
            }

        else:
            train_scores = evaluate_classification(y_train, y_train_pred)
            test_scores = evaluate_classification(y_test, y_test_pred)

            results[name] = {
                "Train_Acc": train_scores[0], "Train_F1": train_scores[3], "Train_Precision": train_scores[1], "Train_Recall": train_scores[2],
                 "Test_Acc": test_scores[0], "Test_F1": test_scores[3], "Test_Precision": test_scores[1], "Test_Recall": test_scores[2]
            }
    return results

def main():
    st.title("HyperTuneML Platform")
    st.write("### ML Algorithms on Inbuilt and Kaggle Datasets")

    data_name = st.sidebar.selectbox("Select Dataset", ("Iris","Breast Cancer","Wine","Diabetes","Digits",
                                                       "Salary","Naive Bayes Classification","Car Evaluation",
                                                       "Heart Disease Classification","Titanic"))

    algorithm = st.sidebar.selectbox("Select Supervised Learning Algorithm", 
                                     ("KNN","SVM","Decision Tree","Naive Bayes","Random Forest","Linear Regression","Logistic Regression"))

    if algorithm not in ["Linear Regression","Logistic Regression","Naive Bayes"]:
        algorithm_type = st.sidebar.selectbox("Select Algorithm Type", ("Classifier","Regressor"))
    else:
        algorithm_type = "Regressor" if algorithm=="Linear Regression" else "Classifier"

    # Load dataset
    data = load_dataset(data_name)
    X, Y = Input_output(data, data_name)
    x_train, x_test, y_train, y_test = train_test_split(X, Y, train_size=0.8)

    # Option to run all models
    if st.sidebar.checkbox("Compare All Models"):
        if algorithm_type == "Regressor":
            all_models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest": RandomForestRegressor(),
                "KNN": KNeighborsRegressor(),
                "SVM": SVR()
            }
            results = compare_models(all_models, x_train, x_test, y_train, y_test, task="regression")
        else:
            all_models = {
                "Logistic Regression": LogisticRegression(max_iter=500),
                "Decision Tree": DecisionTreeClassifier(),
                "Random Forest": RandomForestClassifier(),
                "KNN": KNeighborsClassifier(),
                "SVM": SVC(),
                "Naive Bayes": GaussianNB()
            }
            results = compare_models(all_models, x_train, x_test, y_train, y_test, task="classification")

        # Show results in a DataFrame
        st.write("### Model Comparison Results")
        st.dataframe(pd.DataFrame(results).T)

    else:
        # ✅ Call only once
        data_model_description(algorithm, algorithm_type, data_name, data, X, Y)

if __name__=="__main__":
    st.set_page_config(page_title="HyperTuneML Platform")
    # display_background_image("https://i.morioh.com/52c215bc5f.png", 0.8)
    main()