from flask import Flask, render_template, request, jsonify
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch
import re

app = Flask(__name__)

# Загрузка моделей
print("⏳ Загрузка моделей...")
try:
    sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")
    
    model_name = "sberbank-ai/rugpt3medium_based_on_gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    if torch.cuda.is_available():
        model.to("cuda")
    
    print("✅ Модели загружены!")
except Exception as e:
    print(f"❌ Ошибка: {e}")
    sentiment_analyzer = None
    model = None

def get_recommendation(mood_label):
    if not model:
        return "Сервис недоступен"

    mood_map = {
        "POSITIVE": "радостное и веселое",
        "NEGATIVE": "грустное",
        "NEUTRAL": "спокойное"
    }
    
    current_mood = mood_map.get(mood_label, "нейтральное")
    prompt_text = f"Пользователь чувствует себя {current_mood}. Порекомендуй один фильм. Напиши только название."
    
    inputs = tokenizer(prompt_text, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=50,
            do_sample=True,
            top_p=0.9,
            temperature=0.8
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full_text[len(prompt_text):].strip().replace('"', '')

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        user_text = request.form.get("message", "")
        
        if not user_text.strip():
            return render_template("index.html", error="Введите текст!", mood_class="")
        
        if sentiment_analyzer:
            result = sentiment_analyzer(user_text)[0]
            label = result["label"]
            
            mood_map = {
                "POSITIVE": ("Отличное настроение! 🌟", "theme-positive"),
                "NEGATIVE": ("Немного грустно... 💙", "theme-negative"),
                "NEUTRAL": ("Спокойствие 🌙", "theme-neutral")
            }
            
            mood_text, mood_class = mood_map.get(label, ("Нейтрально", "theme-neutral"))
            recommendation = get_recommendation(label)
            
            return render_template("result.html", 
                                 user_text=user_text,
                                 mood_text=mood_text,
                                 recommendation=recommendation,
                                 mood_class=mood_class)
    
    return render_template("index.html", error="", mood_class="")

if __name__ == "__main__":
    app.run(debug=True)