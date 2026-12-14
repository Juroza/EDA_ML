import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from supervisedAutoEncoder import SupervisedAutoEncoder
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Optimizer


def normalise(X):
    mean = X.mean()
    std = X.std()

    X = (X - mean) / (std + 1e-8)
    return X,mean,std
def saveModel(model:SupervisedAutoEncoder,optimiser:Optimizer,mean,std,epochs,path:str):
    torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimiser.state_dict(),

    "mean": mean.item(),
    "std": std.item(),

    "epochs": epochs,
    "classification_weight": 3.0,
    "window_size": 1200,
    "latent_size": 32

}, path)
def train(epochCount:int,x,y,predictionWeight:int,modelName:str):
    x,mean,std= normalise(X=x)
    x=x.unsqueeze(1)
    model=SupervisedAutoEncoder()
    optimiser= torch.optim.Adam(model.parameters())
    dataset=TensorDataset(x,y)
    loader= DataLoader(dataset,batch_size=32,shuffle=True)


    for epoch in range(epochCount):
        model.train()
        totalLoss=0
        totalReconstructionLoss = 0
        totalPredictionLoss = 0
        correct = 0
        for waveform,label in loader:
            optimiser.zero_grad()
            latent, reconstructed,pred= model(waveform)
            reconstructionLoss= F.mse_loss(reconstructed,waveform)
            predictionLoss=F.cross_entropy(pred,label)
            loss=reconstructionLoss + predictionWeight*predictionLoss
            loss.backward()
            optimiser.step()
            totalLoss+=loss.item()
            totalReconstructionLoss += reconstructionLoss.item()
            totalPredictionLoss += predictionLoss.item()

            correct += (
                pred.argmax(dim=1) == label
            ).sum().item()

        print(
        f"Epoch {epoch + 1}/{epochCount} | "
        f"Loss: {totalLoss / len(loader):.4f} | "
        f"MSE: {totalReconstructionLoss / len(loader):.4f} | "
        f"CE: {totalPredictionLoss / len(loader):.4f} | "
        f"Accuracy: {correct / len(dataset):.2%}"
    )
    saveModel(model,optimiser,mean,std,epochCount,modelName)
    return model
        
    
def dataPrepare(path:str):
    recordPath=path
    data= np.load(recordPath)
    waveformData=data["X_raw"]
    labels=data["y"]
    x=torch.tensor(waveformData,dtype=torch.float32)
    y=torch.tensor(labels,dtype=torch.long)
    return x,y





if __name__ == "__main__":

    recordPath = (
        "/Volumes/TOSHIBA_EXTERNAL_HDD/"
        "WESAD/S2/S2_processed.npz"
    )

    x, y = dataPrepare(recordPath)

    print(x.shape)
    print(y.shape)

    train(100, x, y, 3, "AUTOENCODER-EDA.autoenc")





