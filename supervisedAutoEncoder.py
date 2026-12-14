import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

class SupervisedAutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv1d(1,16,kernel_size=7,padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16,32,kernel_size=7,padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32,64,kernel_size=7,padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64,64,kernel_size=7,padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Flatten(),
            nn.Linear(64 * 75, 32)
        )
        self.decoder= nn.Sequential(
            nn.Linear(32,64*75),
            nn.Unflatten(1,(64,75)),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64,64,3,padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64,32,5,padding=2),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(32,16,5,padding=2),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(16,1,7,padding=3)
        )
        self.classifier = nn.Sequential(
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,2)
        )
    def forward(self,x):
        latent= self.encoder(x)
        reconstructed= self.decoder(latent)
        pred= self.classifier(latent)
        return latent, reconstructed,pred

def loadModel(path: str):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model = SupervisedAutoEncoder()
    model.load_state_dict(checkpoint["model_state_dict"])

    optimiser = torch.optim.Adam(model.parameters())
    optimiser.load_state_dict(checkpoint["optimizer_state_dict"])

    mean = checkpoint["mean"]
    std = checkpoint["std"]
    epochs = checkpoint["epochs"]

    model.eval()

    return model, optimiser, mean, std, epochs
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