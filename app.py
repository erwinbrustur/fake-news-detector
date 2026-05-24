import streamlit as st
import pandas as pd
import requests # Folosim asta pentru a cere scorul de la backend
import os
from dotenv import load_dotenv
from groq import Groq
import spacy

load_dotenv()
st.set_page_config(page_title="Fake News Detector & Fact-Checker", page_icon="🕵️‍♂️", layout="centered")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
BACKEND_URL = os.getenv("BACKEND_URL")

@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_sm")

nlp = load_spacy()

def automed_fact_check(text):
    try:
        client = Groq(api_key=GROQ_API_KEY) 
        prompt = f"""
        Ești un jurnalist expert în fact-checking. Analizează următoarea știre. 
        Identifică afirmația principală și explică pe scurt dacă pare a fi o știre veridică sau dezinformare. 
        Fii concis, obiectiv și oferă răspunsul în maxim 3-4 propoziții în limba română (chiar dacă textul e în engleză).
        
        Textul știrii:
        "{text}"
        """
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="meta-llama/llama-4-scout-17b-16e-instruct", 
            temperature=0.3,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Eroare la conectarea cu LLM-ul. Detalii: {e}"

st.title("🕵️‍♂️ Sistem de Detectare Fake News & Fact-Checking")
st.markdown("Arhitectura Microservicii: **Frontend Streamlit** conectat la **Backend FastAPI**.")

user_input = st.text_area("Lipește aici textul știrii pe care vrei să o verifici:", height=200)

if st.button("Analizează Știrea", type="primary"):
    if len(user_input.strip()) < 10:
        st.warning("Te rog să introduci un text mai lung pentru a putea fi analizat.")
    else:
        with st.spinner('1/3: Se trimite textul către serverul backend FastAPI...'):
            try:
                response = requests.post(BACKEND_URL, json={"text": user_input})
                
                if response.status_code == 200:
                    rezultat_api = response.json()
                    prob_real = rezultat_api["probabilitate_real"]
                    prob_fake = rezultat_api["probabilitate_fake"]
                else:
                    st.error(f"Eroare de la API: {response.text}")
                    prob_real, prob_fake = 0, 0
            except Exception as e:
                st.error(f"❌ Nu s-a putut conecta la Backend. Asigură-te că rulează comanda 'uvicorn api:app'. Detalii: {e}")
                prob_real, prob_fake = 0, 0

        with st.spinner('2/3: Llama 4 analizează contextul și face fact-checking...'):
            explicatie_llm = automed_fact_check(user_input)
            
        with st.spinner('3/3: spaCy extrage entitățile menționate (NER)...'):
            doc = nlp(user_input)
            entitati_gasite = {"PERSON": [], "ORG": [], "GPE": []}
            for ent in doc.ents:
                if ent.label_ in entitati_gasite:
                    if ent.text not in entitati_gasite[ent.label_]:
                        entitati_gasite[ent.label_].append(ent.text)

        st.markdown("---")
        st.subheader("📊 1. Scor BERT (Primit de la Backend API)")

        if prob_real > 0 or prob_fake > 0:
            col1, col2 = st.columns(2)
            with col1:
                if prob_real > prob_fake:
                    st.success(f"✅ **Clasificare: ȘTIRE ADEVĂRATĂ (REAL)**")
                    st.metric(label="Scor de credibilitate", value=f"{prob_real:.2f}%")
                else:
                    st.error(f"❌ **Clasificare: ȘTIRE FALSĂ (MISINFORMATION)**")
                    st.metric(label="Probabilitate de falsitate", value=f"{prob_fake:.2f}%")

            with col2:
                chart_data = pd.DataFrame(
                    {"Probabilitate (%)": [prob_real, prob_fake]},
                    index=["Adevărat (Real)", "Fals (Fake)"]
                )
                st.bar_chart(chart_data)

        st.markdown("---")
        st.subheader("🏷️ 2. Entități Extrase (Named Entity Recognition)")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**👤 Persoane:**")
            if entitati_gasite["PERSON"]:
                for p in entitati_gasite["PERSON"]:
                    st.caption(f"- {p}")
            else:
                st.caption("Nicio persoană detectată.")
                
        with c2:
            st.markdown("**🏢 Organizații:**")
            if entitati_gasite["ORG"]:
                for o in entitati_gasite["ORG"]:
                    st.caption(f"- {o}")
            else:
                st.caption("Nicio organizație detectată.")
                
        with c3:
            st.markdown("**🌍 Locații:**")
            if entitati_gasite["GPE"]:
                for g in entitati_gasite["GPE"]:
                    st.caption(f"- {g}")
            else:
                st.caption("Nicio locație detectată.")

        st.markdown("---")
        st.subheader("🤖 3. Fact-checking automat (Llama 4)")
        st.info(explicatie_llm)