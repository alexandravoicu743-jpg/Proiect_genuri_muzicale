import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models


GENRES = ['rock', 'pop', 'clasica']
DATA_PATH = 'date_muzica'

def extract_features():
    features = []
    labels = []
    
#citesc melodiile
    for genre in GENRES:
        folder = os.path.join(DATA_PATH, genre)
        class_num = GENRES.index(genre)
        
        count = 0
        for filename in os.listdir(folder):
            if filename.endswith(('.wav', '.mp3')):
                try:
                    file_path = os.path.join(folder, filename)
                
                    y, sr = librosa.load(file_path, duration=30)
                 
                    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
                    mfcc_scaled = np.mean(mfcc.T, axis=0)
                    
                    features.append(mfcc_scaled)
                    labels.append(class_num)
                    count += 1
                except Exception as e:
                    print(f"Eroare")
        
        print(f"Gata pentru {genre}! Am gasit {count} melodii.")
    
    return np.array(features), np.array(labels)

# incarc datele
X, y = extract_features()

if len(X) == 0:
    print("eroare, nu am gasit melodii")
else:
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = models.Sequential([
        layers.Dense(256, activation='relu', input_shape=(13,)),
        layers.Dropout(0.3), 
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dense(3, activation='softmax') 
    ])

    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])

 
    
   
    history = model.fit(X_train, y_train, 
                        epochs=100, 
                        batch_size=32, 
                        validation_data=(X_test, y_test))

   
    model.save('model_muzica_final.h5')
   
    print("AI salvat in fisierul 'model_muzica_final.h5'")

   