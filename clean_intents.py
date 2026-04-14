import json
import os
import re

def remove_bold_stars(text):
    # Remove ** around words
    return re.sub(r'\*\*(.*?)\*\*', r'\1', text)

def clean_intents_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    for intent in data['intents']:
        intent['responses'] = [remove_bold_stars(resp) for resp in intent['responses']]
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

# Clean all intents files
files = ['Dataset/intents.json', 'Dataset/intents_hi.json', 'Dataset/intents_mr.json']
for file in files:
    if os.path.exists(file):
        clean_intents_file(file)
        print(f"Cleaned {file}")

print("All intents files cleaned.")