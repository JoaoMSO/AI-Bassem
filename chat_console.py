# -*- coding: utf-8 -*-
"""
Éditeur de Spyder

Ceci est un script temporai
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Charger le modèle et le tokenizer (version légère de GPT-2)
model_name = "/tinyllama-11b-chat-v10q4_k_mgguf.gguf"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Fonction pour générer une réponse
def generate_response(prompt, max_length=50):
    inputs = tokenizer.encode(prompt, return_tensors="pt")
    outputs = model.generate(inputs, max_length=max_length, num_return_sequences=1, no_repeat_ngram_size=2, temperature=0.7)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# Boucle de chat en console
print("Bienvenue dans le chat IA ! Tapez 'quit' pour quitter.")
while True:
    user_input = input("Vous : ")
    if user_input.lower() == "quit":
        print("Au revoir !")
        break
    # Générer une réponse basée sur l'entrée de l'utilisateur
    prompt = f"Utilisateur: {user_input}\nIA:"
    response = generate_response(prompt)
    # Extraire seulement la partie réponse (après "IA:")
    if "IA:" in response:
        response = response.split("IA:")[1].strip()
    print(f"IA : {response}")