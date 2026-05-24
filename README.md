# 🕵️‍♂️ Fake News Detector & Fact-Checking System

Un sistem hibrid de detectare a dezinformării (Fake News) bazat pe o arhitectură de microservicii. Proiectul combină puterea de clasificare rapidă a unui model **BERT** (antrenat local) cu capacitățile de raționament logic ale unui **LLM (Llama 4)** pentru fact-checking detaliat.

---

## 1. 🚀 Arhitectura Proiectului

Sistemul este împărțit în două componente principale, comunicând prin API:
* **Backend (FastAPI):** Servește modelul de Machine Learning (`bert-base-uncased` fine-tuned) și calculează probabilitățile matematice ca un text să fie dezinformare, bazându-se pe tiparele lingvistice.
* **Frontend (Streamlit):** O interfață web intuitivă care preia textul utilizatorului, interoghează backend-ul, extrage entitățile menționate (NER prin **spaCy**) și generează o explicație de fact-checking folosind **Groq API (Llama 4)**.

## 2. 🧠 Despre Model și Date (Machine Learning)

* **Model:** `bert-base-uncased`
* **Set de date:** [WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) (~72.000 articole).
* **Descoperiri și Limitări (Efectul Clever Hans):** În timpul dezvoltării, s-a observat empiric că modelele de tip Transformer tind să devină "detectoare de stil" (reacționând puternic la senzaționalism, caps lock sau cuvinte de alarmare), putând eșua în a detecta știri false scrise pe un ton academic. Această limitare de generalizare a fost rezolvată prin arhitectura hibridă, adăugând LLM-ul ca al doilea nivel de filtrare logică și contextuală.

## 3. 🛠️ Tehnologii Folosite

* **Limbaj:** Python 3.10+
* **Machine Learning & NLP:** PyTorch, HuggingFace Transformers, spaCy, scikit-learn
* **LLM Integration:** Groq API (Llama-4-scout)
* **Web & API:** FastAPI, Uvicorn, Streamlit, Requests, Pandas
* **Securitate:** python-dotenv (pentru gestionarea variabilelor de mediu și ascunderea cheilor API)

## 4. ⚙️ Instalare și Configurare

1. **Clonează acest repository:**
   ```bash
   git clone [https://github.com/erwinbrustur/fake-news-detector.git](https://github.com/erwinbrustur/fake-news-detector.git)
   cd fake-news-detector
   ```

2. **Creează un mediu virtual și instalează dependențele:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Pentru Linux/Mac
   venv\Scripts\activate     # Pentru Windows
   pip install -r requirements.txt
   ```

3. **Descarcă modelul de limbaj pentru spaCy:**
   ```bash
   python -m spacy download en_core_web_sm
   ```

4. **Configurarea Variabilelor de Mediu (.env):**
   Pentru a proteja cheile API și căile locale, proiectul folosește un fișier `.env`.
   Creează un fișier numit exact `.env` în folderul principal al proiectului și adaugă următoarele rânduri (înlocuind cu datele tale):
   ```env
   GROQ_API_KEY=cheia_ta_api_groq_aici
   NEWS_API_KEY=cheia_ta_api_news_aici
   BACKEND_URL=http://localhost:8000/predict
   MODEL_DIR=./model_salvat/
   ```

## 5. 🏃‍♂️ Cum se rulează aplicația

Deoarece sistemul folosește o arhitectură de microservicii, vei avea nevoie de **două terminale** deschise simultan în mediul tău de dezvoltare (ex: VS Code).

**Terminal 1 (Pornire Backend API):**
   ```bash
   uvicorn api:app --reload
   ```
   *Motorul ML va porni pe `http://localhost:8000`. Poți testa endpoint-ul interactiv la `http://localhost:8000/docs`.*

**Terminal 2 (Pornire Frontend Web):**
   ```bash
   streamlit run app.py
   ```
   *Interfața utilizator se va deschide automat în browser-ul tău implicit.*

---