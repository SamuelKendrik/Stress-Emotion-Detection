from features.preprocess import extract_features, get_label
import os

file = "dataset/Actor_01/03-01-05-01-01-01-01.wav"

print("Label:", get_label(os.path.basename(file)))
print("Features shape:", extract_features(file).shape)