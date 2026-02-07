import sys
import os
import numpy as np
import librosa
import tensorflow as tf

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def predict_emotion(file_path):
    # 1. Check if model exists
    if not os.path.exists('best_model.h5'):
        print("Error: 'best_model.h5' not found. Please train the model first.")
        return

    # 2. Load Model
    print("Loading model...")
    model = tf.keras.models.load_model('best_model.h5')
    
    # 3. Define Labels (Must be alphabetical, as LabelEncoder sorts them)
    emotions = ['angry', 'calm', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
    
    # 4. Process Audio
    try:
        y, sr = librosa.load(file_path, sr=22050)
        y, _ = librosa.effects.trim(y)
        
        # Pad to 3 seconds
        max_len = 22050 * 3
        if len(y) > max_len: y = y[:max_len]
        else: y = np.pad(y, (0, max_len - len(y)), mode='constant')
        
        # Spectrogram
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        log_mel = librosa.power_to_db(mel)
        input_data = log_mel[np.newaxis, ..., np.newaxis]
        
        # 5. Predict
        prediction = model.predict(input_data, verbose=0)
        idx = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        print(f"\n-----------------------------")
        print(f"File: {os.path.basename(file_path)}")
        print(f"Predicted Emotion: {emotions[idx].upper()}")
        print(f"Confidence: {confidence:.2f}%")
        print(f"-----------------------------")
        
    except Exception as e:
        print(f"Error processing audio: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict_emotion(sys.argv[1])
    else:
        print("Usage: python predict.py <path_to_wav_file>")