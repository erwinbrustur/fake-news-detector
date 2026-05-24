import pandas as pd
import numpy as np
import os
import torch
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score, classification_report
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW

# --- 1. ÎNCĂRCAREA DATELOR ---
print("1. Încarcam datele...")
cale_csv = os.getenv("WELFAKE_CSV_PATH")
df = pd.read_csv(cale_csv)

df = df.dropna(subset=['title', 'text', 'label'])

df['full_text'] = df['title'] + " " + df['text']

df['label'] = df['label'].astype(int)

df = df[['full_text', 'label']]

print(f"Setul complet de date are {len(df)} articole.")

train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

print(f"-> Date de antrenament: {len(train_df)}")
print(f"-> Date de evaluare/testare: {len(val_df)}")

# --- 2. TOKENIZAREA ---
print("\n2. Tokenizam datele")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True)

def tokenize_data(texts, labels, max_len=256):
    input_ids, attention_masks = [], []
    for text in texts:
        encoded_dict = tokenizer(
            text, add_special_tokens=True, max_length=max_len,
            padding='max_length', truncation=True, return_attention_mask=True, return_tensors='pt'
        )
        input_ids.append(encoded_dict['input_ids'])
        attention_masks.append(encoded_dict['attention_mask'])
    return TensorDataset(torch.cat(input_ids, dim=0), torch.cat(attention_masks, dim=0), torch.tensor(labels.values))

train_dataset = tokenize_data(train_df['full_text'], train_df['label'])
val_dataset = tokenize_data(val_df['full_text'], val_df['label'])

train_dataloader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=16)
val_dataloader = DataLoader(val_dataset, sampler=SequentialSampler(val_dataset), batch_size=16)

# --- 3. ANTRENAREA ---
print("\n3. Incepem antrenarea modelului BERT pe tot setul de date...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
model.cuda()
optimizer = AdamW(model.parameters(), lr=2e-5, eps=1e-8)

epochs = 3
for epoch_i in range(epochs):
    print(f"\n======== Epoca {epoch_i + 1} / {epochs} ========")
    model.train()
    for step, batch in enumerate(train_dataloader):
        if step % 200 == 0 and not step == 0:
            print(f"  Batch {step} din {len(train_dataloader)}.")
        
        b_input_ids, b_input_mask, b_labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        model.zero_grad()        
        outputs = model(b_input_ids, attention_mask=b_input_mask, labels=b_labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

# --- 4. EVALUAREA ---
print("\n4. Evaluam modelul pe datele de test...")
model.eval()
predictions, true_labels = [], []

for batch in val_dataloader:
    b_input_ids, b_input_mask, b_labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
    with torch.no_grad():
        outputs = model(b_input_ids, attention_mask=b_input_mask)
    
    logits = outputs.logits.detach().cpu().numpy()
    label_ids = b_labels.to('cpu').numpy()
    
    predictions.append(np.argmax(logits, axis=1).flatten())
    true_labels.append(label_ids.flatten())

predictions = np.concatenate(predictions)
true_labels = np.concatenate(true_labels)

acuratete = accuracy_score(true_labels, predictions)
print(f"\n✅ ACURATEȚEA FINALĂ A MODELULUI: {acuratete * 100:.2f}%")
print("\nRaport detaliat de clasificare:")
print(classification_report(true_labels, predictions, target_names=['Fake', 'Real'], digits=4))

# --- 5. SALVAREA MODELULUI ---
print("\n5. Salvam modelul antrenat...")
output_dir = os.getenv("MODEL_DIR", "./model_salvat/")
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"Gata! Modelul a fost salvat. Acum poti rula 'streamlit run app.py' pentru Frontend.")