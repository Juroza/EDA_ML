import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from supervisedAutoEncoder import SupervisedAutoEncoder
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Optimizer
import matplotlib.pyplot as plt
import torch
from supervisedAutoEncoder import SupervisedAutoEncoder,loadModel
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from training import dataPrepare,train
import joblib

SUBJECT_SOURCES=["/Volumes/TOSHIBA_EXTERNAL_HDD/WESAD/S4/S4_processed.npz","/Volumes/TOSHIBA_EXTERNAL_HDD/WESAD/S2/S2_processed.npz","/Volumes/TOSHIBA_EXTERNAL_HDD/WESAD/S3/S3_processed.npz"]

SET_X=[]
SET_Y=[]
handcraftedFeatures=[]
for source in SUBJECT_SOURCES:
    x,y= dataPrepare(source)
    SET_X.append(x)
    SET_Y.append(y)
    data=np.load(source)
    handcraftedFeatures.append(data["X_features"])

X=torch.cat(SET_X,dim=0)
Y=torch.cat(SET_Y,dim=0)

handcraftedFeatures = np.concatenate(
    handcraftedFeatures,
    axis=0
)
modelPath="COMBINED_S2_S3_S4.autoenc"
model=train(100,X,Y,4,modelPath)




model, optimiser, mean, std, epochs = loadModel(modelPath)


X_normalised = (X - mean) / (std + 1e-8)
X_normalised = X_normalised.unsqueeze(1)


model.eval()
with torch.no_grad():
    latentFeatures= model.encoder(X_normalised).numpy()
hybridFeatures = np.concatenate(
    (handcraftedFeatures, latentFeatures),
    axis=1
)
scaler= StandardScaler()
XScaled= scaler.fit_transform(hybridFeatures)
knn = KNeighborsClassifier(
    n_neighbors=7,
    metric="euclidean",
    weights="uniform"
)

knn.fit(XScaled, Y.numpy())
joblib.dump({
    "knn": knn,
    "scaler": scaler
}, "COMBINED_S2_S3_S4_KNN.joblib")