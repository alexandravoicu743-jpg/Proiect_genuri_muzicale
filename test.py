import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model


model = load_model('model_muzica_final.h5')
GENRES = ['rock', 'pop', 'clasica']

def prezice_gen(cale_fisier):
    try:
        print(f"\nAnalizez melodia")
        
        # Încarc sunetul
        y, sr = librosa.load(cale_fisier, duration=30)
        
  
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        mfcc_scaled = mfcc_scaled.reshape(1, -1)
        
      
        predictie = model.predict(mfcc_scaled)
        clasa_ghicita = np.argmax(predictie)
        
        print(f"\nRezultat: Melodia este genul: {GENRES[clasa_ghicita].upper()}!")
        print(f"Probabilități: Rock: {predictie[0][0]:.2f}, Pop: {predictie[0][1]:.2f}, Clasică: {predictie[0][2]:.2f}")
        
    except Exception as e:
        print(f"Eroare: Nu am putut citi fișierul.")


prezice_gen('test4.mp3')