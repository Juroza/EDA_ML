import numpy as np
import torch
import joblib
import matplotlib.pyplot as plt
import torch
from sklearn.preprocessing import StandardScaler
from supervisedAutoEncoder import SupervisedAutoEncoder,loadModel
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
model, optimiser, mean, std, epochs = loadModel(
    "COMBINED_S2_S3_S4.autoenc"
)

checkpoint = joblib.load("COMBINED_S2_S3_S4_KNN.joblib")

knn = checkpoint["knn"]
scaler = checkpoint["scaler"]
recordPath = (
    "/Volumes/TOSHIBA_EXTERNAL_HDD/"
    "WESAD/S16/S16_processed.npz"
)

data = np.load(recordPath)

waveformData = data["X_raw"]
handcraftedFeatures = data["X_features"]
y_true = data["y"]

x = torch.tensor(waveformData, dtype=torch.float32)
x = (x - mean) / (std + 1e-8)
x = x.unsqueeze(1)

model.eval()
with torch.no_grad():
    latentFeatures= model.encoder(x).numpy()
hybridFeatures= np.concatenate((handcraftedFeatures,latentFeatures),axis=1)

X_test= scaler.transform(hybridFeatures)

y_pred=knn.predict(X_test)
print("Accuracy:",
      accuracy_score(y_true, y_pred))

print("Balanced accuracy:",
      balanced_accuracy_score(y_true, y_pred))

print("F1 score:",
      f1_score(y_true, y_pred, zero_division=0))

print("\nClassification report:")

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Baseline", "Stress"],
    zero_division=0
))

print("\nConfusion matrix:")

print(confusion_matrix(
    y_true, y_pred, labels=[0, 1]
))