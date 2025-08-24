import torch 
import torchvision 

import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torch.functional as F 
import torchvision.transforms as transforms

from model import UNet

import os

#####  GLOBAL 
T= 1000
LR = 1e-5
betas = torch.linspace(1e-4, 0.02,T)
alphas = 1 - betas
alphas_bar = torch.cumprod(alphas,dim=0)
##### 

if "LOCAL_RANK" in os.environ:
    print(f"RANK={os.environ.get('RANK')} LOCAL_RANK={os.environ['LOCAL_RANK']} "
          f"WORLD_SIZE={os.environ.get('WORLD_SIZE')} "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
print(f"torch.cuda.device_count()={torch.cuda.device_count()}")

def ddp_setup():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl")

class DistributedTrainer:
    def __init__(self, 
                 model, 
                 train_data, 
                 optimizer, 
                 rank,
                 save_steps):
        self.rank = rank 
        self.model = model.to(rank)
        self.train_data = train_data 
        self.optimizer = optimizer 
        self.model = DDP(model,device_ids=[rank])
        self.save_steps = save_steps
    
    def _run_batch(self, X,y):
        device = self.rank 
        X,y = X.to(device),y.to(device)
        alphas_bar = alphas_bar.to(device)

        t_batch = torch.randint(0, T, size=(X.shape[0],)).to(device)
        noise_batch = torch.randn(X.shape[0],3,32,32).to(device)

        alpha_bar_batch = alphas_bar[t_batch].view(-1,1,1,1)
        X_scaled = alpha_bar_batch*X + torch.sqrt(1 - alpha_bar_batch)*noise_batch
        estimated_noise = self.model(X_scaled, t_batch)

        loss = F.mse_loss(estimated_noise, noise_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
    
    def _run_epoch(self,epoch):
        b_sz = len(next(iter(self.train_data))[0])
        print(f"[GPU{self.gpu_id}] Epoch {epoch} | Batchsize: {b_sz} | Steps: {len(self.train_data)}")
        self.train_data.sampler.set_epoch(epoch)
        for X,y in self.train_data:
            self._run_batch(X,y)

    def _save_checkpoint(self,epoch):
        checkpoint = self.model.module.state_dict()
        PATH = 'checkpoint.pt'
        torch.save(checkpoint, PATH)
        print(f"Epoch {epoch} | Training checkpoint saved at {PATH}")
    
    def train(self, epochs):
        for epoch in range(epochs):
            self._run_epoch(epoch)
            if self.rank == 0 and epoch % self.save_steps:
                self._save_checkpoint(epoch)


def load_dist_cifar10(batch_size):
    transform = transforms.Compose(
                [transforms.ToTensor(),
                 transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=False, transform=transform)
    return DataLoader(
        trainset, 
        batch_size=batch_size,
        pin_memory=True,
        shuffle=False, 
        sampler=DistributedSampler(trainset))


def cleanup():
    dist.destory_process_group()

def main(save_steps, epochs, batch_size):
    ddp_setup()
    model = UNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_data = load_dist_cifar10(batch_size)
    trainer = DistributedTrainer(model, train_data, optimizer, save_steps)
    trainer.train(epochs)
    cleanup()

if __name__ == "__main__":
    save_steps = 10
    epochs = 10
    batch_size = 64
    main(save_steps,epochs, batch_size)