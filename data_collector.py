import requests
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("NEWS_API_KEY")
BASE_URL = os.getenv("NEWS_API_BASE_URL")
DIRECTOR_DATE = os.getenv("DATA_DIR")

URL = f"{BASE_URL}?country=us&category=technology&apiKey={API_KEY}"

DIRECTOR_DATE = r"D:\Facultate\NLP SI SNA\Data"

def colecteaza_stiri_noi():
    print("📡 Se contactează serverele NewsAPI...")
    
    if not os.path.exists(DIRECTOR_DATE):
        os.makedirs(DIRECTOR_DATE)
        print(f"📁 S-a creat folderul: {DIRECTOR_DATE}")
    
    try:
        response = requests.get(URL)
        
        if response.status_code == 200:
            date_json = response.json()
            articole = date_json.get("articles", [])
            
            stiri_extrase = []
            
            for articol in articole:
                titlu = articol.get("title", "")
                descriere = articol.get("description", "")
                sursa = articol["source"].get("name", "Sursă Necunoscută")
                url_articol = articol.get("url", "")
                
                if titlu and descriere:
                    stiri_extrase.append({
                        "Titlu": titlu,
                        "Text": descriere,
                        "Text_Complet": titlu + ". " + descriere,
                        "Sursa": sursa,
                        "Link": url_articol
                    })
            
            if stiri_extrase:
                df = pd.DataFrame(stiri_extrase)
                
                cale_fisier = os.path.join(DIRECTOR_DATE, "stiri_recente_api.csv")
                
                df.to_csv(cale_fisier, index=False, encoding='utf-8-sig')
                
                print(f"✅ Succes! Pipeline-ul a extras {len(stiri_extrase)} articole noi.")
                print(f"💾 Datele au fost salvate exact la: '{cale_fisier}'.")
                print("\nPrimele 3 știri colectate:")
                for i in range(min(3, len(stiri_extrase))):
                    print(f"- [{stiri_extrase[i]['Sursa']}] {stiri_extrase[i]['Titlu']}")
            else:
                print("⚠️ Nu s-au găsit articole cu text valid în acest moment.")
                
        else:
            print(f"❌ Eroare la conectarea cu API-ul: Cod {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"❌ A apărut o eroare neașteptată în execuția pipeline-ului: {e}")

if __name__ == "__main__":
    print("=== PIPELINE COLECTARE DATE (DATA COLLECTION) ===")
    colecteaza_stiri_noi()