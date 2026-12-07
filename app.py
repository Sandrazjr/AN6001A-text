import gradio as gr
import joblib
import os

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict(headline):
    X = vectorizer.transform([headline])
    result = model.predict(X)
    return result[0]

iface = gr.Interface(
    fn=predict,
    inputs="text",
    outputs="text"
)

iface.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
