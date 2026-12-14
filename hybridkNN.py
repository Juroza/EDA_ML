import matplotlib.pyplot as plt
import torch
from supervisedAutoEncoder import SupervisedAutoEncoder,loadModel
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

model, optimiser, mean, std, epochs = loadModel(
    "AUTOENCODER-EDA.autoenc"
)

recordPath = "/Volumes/TOSHIBA_EXTERNAL_HDD/WESAD/S2/S2_processed.npz"

data = np.load(recordPath)

waveformData = data["X_raw"]
handcraftedFeatures = data["X_features"]
y = data["y"]

x = torch.tensor(waveformData, dtype=torch.float32)
x = (x - mean) / (std + 1e-8)
x = x.unsqueeze(1)

model.eval()
with torch.no_grad():
    latentFeatures= model.encoder(x).numpy()
hybridFeatures= np.concatenate((handcraftedFeatures,latentFeatures),axis=1)
scaler= StandardScaler()
XScaled= scaler.fit_transform(hybridFeatures)
knn = KNeighborsClassifier(
    n_neighbors=7,
    metric="euclidean",
    weights="uniform"
)

knn.fit(XScaled, y)
predictions = knn.predict(XScaled)

print(predictions)
import joblib

joblib.dump(
    {
        "knn": knn,
        "scaler": scaler
    },
    "EDA-Hybrid-KNN.joblib"
)