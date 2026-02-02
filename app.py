import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    precision_score,
    recall_score
)

def main():
    st.title("Binary classification Web App")
    st.sidebar.title("Binary classification Web App")
    st.markdown("Are your mushrooms edible or poisonous? 🍄")
    st.sidebar.markdown("Are your mushrooms edible or poisonous? 🍄")
    
    @st.cache_data(persist=True)
    def load_data():
        data=pd.read_csv('mushrooms.csv')
        label=LabelEncoder()
        for col in data.columns:
            data[col]=label.fit_transform(data[col])
        return data
    def split(df):
        x=df.drop(['class'],axis=1)
        y=df['class']
        X_train,X_test,Y_train,Y_test=train_test_split(x,y,test_size=0.3,random_state=42)
        return X_train,X_test,Y_train,Y_test
    def plot_metrics(metric_list):
        if 'Confusion Matrix' in metric_list:
            st.subheader("Confusion Matrix")
            fig,ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(Y_test,Y_pred,display_labels=class_names,ax=ax)
            st.pyplot(fig)
            
        if 'ROC curve' in metric_list:
            st.subheader("ROC curve")
            fig, ax = plt.subplots()
            RocCurveDisplay.from_estimator(model,X_test,Y_test,ax=ax)
            st.pyplot(fig)

        if 'Precision-Recall curve' in metric_list:
            st.subheader("Precision-Recall curve")
            fig, ax = plt.subplots()
            PrecisionRecallDisplay.from_estimator(model,X_test,Y_test,ax=ax)
            st.pyplot(fig)

    
    df = load_data()
    X_train,X_test,Y_train,Y_test=split(df)
    class_names=['edible','poisonous']
    st.sidebar.subheader("Choose Classifier")
    classifier = st.sidebar.selectbox("Classifier",('SupportVectorMachine','LogisticRegression','RandomForest'))
    
    if classifier == 'SupportVectorMachine':
        st.sidebar.subheader("Model Hyperparameters")
        C=st.sidebar.number_input("C (Regularization Parameter)",0.01,10.0,step=0.01,key='C_SVM')  
        kernel=st.sidebar.radio("Kernel",("rbf","linear"),key='kernel')
        gamma=st.sidebar.radio("Gamma (Kernel coefficient)",("scale","auto"),key='gamma')
        metric_list=st.sidebar.multiselect("what metric to plot?",('Confusion Matrix','ROC curve','Precision-Recall curve'))
        if st.sidebar.button("Classify",key='classify'):
            st.subheader("SupportVectorMachine Results")
            model=SVC(C=C,kernel=kernel,gamma=gamma)
            model.fit(X_train,Y_train)
            Y_pred=model.predict(X_test)
            st.write("Accuracy: ",np.round(accuracy_score(Y_test,Y_pred),2))
            st.write("Precision: ",np.round(precision_score(Y_test,Y_pred,labels=class_names),2))
            st.write("Recall: ",np.round(recall_score(Y_test,Y_pred,labels=class_names),2))
            plot_metrics(metric_list)
            
    elif classifier == 'LogisticRegression':
        st.sidebar.subheader("Model Hyperparameters")
        C=st.sidebar.number_input("C (Regularization Parameter)",0.01,10.0,step=0.01,key='C_LR')  
        max_iter=st.sidebar.slider("Maximum number of iterations",100,500,key='max_iter')
        metric_list=st.sidebar.multiselect("what metric to plot?",('Confusion Matrix','ROC curve','Precision-Recall curve'))
        if st.sidebar.button("Classify",key='classify'):
            st.subheader("LogisticRegression Results")
            model=LogisticRegression(C=C,max_iter=max_iter)
            model.fit(X_train,Y_train)
            Y_pred=model.predict(X_test)
            st.write("Accuracy: ",np.round(accuracy_score(Y_test,Y_pred),2))
            st.write("Precision: ",np.round(precision_score(Y_test,Y_pred,labels=class_names),2))
            st.write("Recall: ",np.round(recall_score(Y_test,Y_pred,labels=class_names),2))
            plot_metrics(metric_list)
            
    elif classifier == 'RandomForest':
        st.sidebar.subheader("Model Hyperparameters")
        n_estimators=st.sidebar.number_input("The number of trees in the forest",100,5000,step=10,key='n_estimators')
        max_depth=st.sidebar.number_input("The maximum depth of trees in the forest",4,12,step=1,key='max_depth')
        bootstrap=st.sidebar.radio('Bootstrap samples while building trees',(True,False),key='bootstrap')
        metric_list=st.sidebar.multiselect("what metric to plot?",('Confusion Matrix','ROC curve','Precision-Recall curve'))
        if st.sidebar.button("Classify",key='classify'):
            st.subheader("RandomForest Results")
            model=RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,bootstrap=bootstrap,n_jobs=-1)
            model.fit(X_train,Y_train)
            Y_pred=model.predict(X_test)
            st.write("Accuracy: ",np.round(accuracy_score(Y_test,Y_pred),2))
            st.write("Precision: ",np.round(precision_score(Y_test,Y_pred,labels=class_names),2))
            st.write("Recall: ",np.round(recall_score(Y_test,Y_pred,labels=class_names),2))
            plot_metrics(metric_list)
    
    if st.sidebar.checkbox("Show raw-data",False):
        st.subheader("Mushroom Dataset (Classification)")
        st.write(df)
        
if __name__ == '__main__':

    main()
