import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    pipeline
)
from datasets import Dataset
import pandas as pd
import os

class ModelFineTuner:
    def __init__(self, base_model="microsoft/phi-2"):
        self.base_model = base_model
        
        print(f"🔧 Chargement du modèle {base_model}...")
        
        # Charger tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model,
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Charger modèle
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True
        )
        
        self.fine_tuned_model = None
        print("✅ FineTuner prêt")
    
    def prepare_data(self, csv_path):
        """Prépare les données de fine-tuning"""
        print(f"📊 Préparation données depuis {csv_path}")
        
        # Vérifier si fichier existe
        if not os.path.exists(csv_path):
            print(f"⚠️ Fichier non trouvé, création exemple...")
            # Créer exemple
            sample_data = {
                'question': [
                    'Quelle est la politique de télétravail?',
                    'À quelle heure sont les sauvegardes?',
                    'Combien de jours de congés payés?'
                ],
                'reponse': [
                    'La politique permet jusqu\'à 3 jours de télétravail par semaine.',
                    'Les sauvegardes sont quotidiennes à 2h00.',
                    'Il y a 25 jours de congés payés par an.'
                ]
            }
            df = pd.DataFrame(sample_data)
            df.to_csv(csv_path, index=False)
            print(f"✅ Exemple créé: {csv_path}")
        else:
            df = pd.read_csv(csv_path)
            print(f"✅ {len(df)} exemples chargés")
        
        # Formater
        formatted_data = []
        for _, row in df.iterrows():
            text = f"Question: {row['question']}\nRéponse: {row['reponse']}\n\n"
            formatted_data.append({"text": text})
        
        dataset = Dataset.from_list(formatted_data)
        
        # Tokenisation
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=512
            )
        
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        print(f"📝 Dataset tokenisé: {len(tokenized_dataset)} exemples")
        return tokenized_dataset
    
    def train(self, train_dataset, output_dir="./fine_tuned_model"):
        """Entraîne le modèle"""
        print("🚀 Début entraînement...")
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=1,  # Réduit pour éviter OOM
            gradient_accumulation_steps=4,
            warmup_steps=50,
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="no",
            save_total_limit=2,
            fp16=torch.cuda.is_available(),
            push_to_hub=False,
            report_to="none"
        )
        
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
        )
        
        trainer.train()
        
        # Sauvegarde
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Charger modèle fine-tuné
        self.fine_tuned_model = AutoModelForCausalLM.from_pretrained(
            output_dir,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True
        )
        
        print(f"✅ Modèle sauvegardé: {output_dir}")
        return output_dir
    
    def generate(self, prompt, max_length=100, temperature=0.7):
        """Génère du texte"""
        print(f"🧠 Génération pour: '{prompt[:50]}...'")
        
        model_to_use = self.fine_tuned_model if self.fine_tuned_model else self.model
        
        input_text = f"Question: {prompt}\nRéponse:"
        inputs = self.tokenizer(input_text, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model_to_use.generate(
                inputs.input_ids,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extraire réponse
        if "Réponse:" in generated_text:
            response = generated_text.split("Réponse:")[1].strip()
        else:
            response = generated_text
        
        return response
    
    def test_generation(self):
        """Teste la génération - AJOUTÉ CETTE MÉTHODE"""
        test_prompts = [
            "Quelle est la politique de télétravail?",
            "À quelle heure sont les sauvegardes?",
            "Bonjour, comment ça va?"
        ]
        
        results = []
        for prompt in test_prompts:
            try:
                response = self.generate(prompt, max_length=80, temperature=0.7)
                results.append((prompt, response))
                print(f"📝 Test: {prompt}")
                print(f"🤖 Réponse: {response}")
            except Exception as e:
                results.append((prompt, f"Erreur: {e}"))
        
        return results