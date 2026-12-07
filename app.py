import pandas as pd
df=pd.read_csv("/content/News Category (Text).csv")
X=df['headline']
Y=df['category']
from sklearn.feature_extraction.text import CountVectorizer
X_CV=CountVectorizer().fit_transform(X)
from sklearn.model_selection import train_test_splitfrom sklearn.model_selection import train_test_split
from sklearn import linear_model
X_train, X_test, y_train, y_test = train_test_split(X_CV, Y, test_size=0.2, random_state=42)
model=linear_model.LogisticRegression()
model.fit(X_train,y_train)
pred=model.predict(X_test)
from sklearn.metrics import accuracy_score
accuracy_score(y_test,pred)
import joblib
joblib.dump(model,'model.pkl')
joblib.dump(CountVectorizer(),'vectorizer.pkl')
q=input("enter headline:")
model=linear_model.LogisticRegression()
model.fit(X_train,y_train)
pred=model.predict(X_test)
from sklearn.metrics import accuracy_score
accuracy_score(y_test,pred)
import joblib
import gradio as gr
vectorizer=joblib.load("vectorizer.pkl")
model= joblib.load("model.pkl")

def predict(headline):
  X_emb=vectorizer.transform([headline])
  pred=model.predict(X_emb)
  return pred[0]

iface=gr.Interface(fn=predict,inputs="text",outputs="text")
iface.launch(server_name="0.0.0.0")
