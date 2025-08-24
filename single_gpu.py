import torch
import torchvision
import torch.nn.functional as F
import torchvision.transforms as transforms

import numpy as np
from tqdm import tqdm

from model import UNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@torch.no_grad()
def sample_lagenvin_dyanmics(model, betas, T):
  betas = betas.to(device)
  alphas = (1 - betas).to(device)
  alphas_bar = torch.cumprod(alphas,dim=0).to(device)

  X = torch.randn(1,3,32,32).to(device)
  for t in tqdm(range(T-1,0,-1)):
    t = torch.tensor([t]).unsqueeze(1).to(device)
    z = torch.randn_like(X).to(device)
    weight = (1 - alphas[t])/torch.sqrt(1 - alphas_bar[t])
    X = 1.0 / torch.sqrt(alphas[t]) * (X - weight*model(X,t)) + torch.sqrt(betas[t])*z
  return X

def run_epoch(model, optimizer, train_loader, betas,T,logging=True):
  alphas = 1 - betas
  alphas_bar = torch.cumprod(alphas,dim=0).to(device)
  total_loss = 0
  loss_samples = []
  grad_norms = []
  for i,(X,_) in enumerate(tqdm(train_loader)):
    X = X.to(device)
    t_batch = torch.randint(0, T, size=(X.shape[0],)).to(device)
    noise_batch = torch.randn(X.shape[0],3,32,32).to(device)

    alpha_bar_batch = alphas_bar[t_batch].view(-1,1,1,1)
    X_scaled = alpha_bar_batch*X + torch.sqrt(1 - alpha_bar_batch)*noise_batch
    estimated_noise = model(X_scaled, t_batch)

    loss = F.mse_loss(estimated_noise, noise_batch)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    total_loss += loss.item()
    if logging and i % 10 == 0:
      tqdm.write(f"Batch: {i}, loss: {loss.item():.4f}")
      loss_samples.append(loss.item())
      grad_norms.append(grad_norm)
  return loss_samples,grad_norms


def load_cifar10_data(batch_size=128):
  transform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


  trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)
  trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                          shuffle=True, num_workers=2)
  
  # testset = torchvision.datasets.CIFAR10(root='./data', train=False,
  #                                        download=True, transform=transform)
  # testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
  #                                          shuffle=False, num_workers=2)
  return trainloader 


##  CONFIG 
T= 1000
betas = torch.linspace(1e-4, 0.02,T)



def train(epochs=20):
  trainloader = load_cifar10_data()

  network = UNet()
  network = network.to(device)
  optimizer = torch.optim.Adam(network.parameters(), lr=1e-5)

  epochs_loss = []
  for i in tqdm(range(20)):
    epoch_loss, _ = run_epoch(network, optimizer, trainloader, betas, T)
    epochs_loss.append(np.mean(epoch_loss))

  mse_epochs = np.array([np.mean(e[0]) for e in epochs_loss])

  torch.save(network.state_dict(), "diffusion.pth")

def inference():  
  import matplotlib.pyplot as plt 

  model = UNet().to(device)
  model.load_state_dict(torch.load("diffusion.pth"))

  sample = sample_lagenvin_dyanmics(model, betas,T, device)
  sample = sample.squeeze(0).cpu().numpy()
  sample = np.transpose(sample, (1,2,0))
  plt.imsave("sample.png",sample)


if __name__ == "__main__":
  train()