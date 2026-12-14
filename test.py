import matplotlib.pyplot as plt
import torch
from supervisedAutoEncoder import SupervisedAutoEncoder,loadModel
import numpy as np
def test(model:SupervisedAutoEncoder,X):

    with torch.no_grad():
        reconstructed, prediction, latent = model(X)

    windowIndex = 0

    plt.plot(
        X[windowIndex, 0].numpy(),
        label="Original"
    )

    plt.plot(
        reconstructed[windowIndex, 0].numpy(),
        label="Reconstructed"
    )

    plt.legend()
    plt.show()

recordPath="/Volumes/TOSHIBA_EXTERNAL_HDD/WESAD/S2/S2_processed.npz"
data= np.load(recordPath)
waveformData=data["X_raw"]
labels=data["y"]
x=torch.tensor(waveformData,dtype=torch.float32)
x=x.unsqueeze(1)
model, optimiser, mean, std, epochs=loadModel("AUTOENCODER-EDA.autoenc")
if(model!=None):
    test(model,x)
