import torch
import torch.nn as nn
import torch.nn.functional as F


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ConvReluBlock(nn.Module):
  def __init__(self, in_channels, out_channels, kernel_size=3,
               stride=1,padding=1,time_embed_dim=128,
               num_groups=8):
    super().__init__()
    self.conv1 = nn.Sequential(
        nn.GroupNorm(num_groups, in_channels),
        nn.SiLU(),
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
    )
    self.conv2 = nn.Sequential(
        nn.GroupNorm(num_groups, out_channels),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size, stride,padding)
    )

    self.proj_t_layer = nn.Sequential(
        nn.Linear(time_embed_dim, out_channels),
        nn.SiLU(),
        nn.Linear(out_channels,out_channels)
    )

    self.residual_proj = (
        nn.Conv2d(in_channels,out_channels,kernel_size=1,padding=0)
        if in_channels != out_channels else nn.Identity()
    )

  def forward(self,x,t):
    residual = self.residual_proj(x)
    t_proj = self.proj_t_layer(t)[:,:,None,None]

    x = self.conv1(x)
    x += t_proj
    x = self.conv2(x)
    return x + residual

class PositionalEncoder(nn.Module):
  def __init__(self, d):
    super().__init__()
    self.d = d
    i = torch.arange(0, d // 2, dtype=torch.float32)
    self.freqs = 1.0 /  (10000 ** (2*i/d))
    self.freqs = self.freqs.to(device)

  def forward(self,t):
    sinusoids = t[:,None] * self.freqs[None,:]
    embeds = torch.zeros((t.shape[0],self.d))
    embeds[:,0::2] = torch.sin(sinusoids).squeeze(1)
    embeds[:,1::2] = torch.cos(sinusoids).squeeze(1)
    return embeds

class UNet(nn.Module):
  """
  Implementation of UNet architecture for DDPM (Ho et al 2020) with sinusodial
  embeddings for timestamps.
  """
  def __init__(self, t_embed_dim=128,layers=(64,128,256,512)):
    super().__init__()
    self.n = len(layers)

    self.pe = PositionalEncoder(t_embed_dim)
    self.pool = nn.MaxPool2d(2,2)

    self.input_layer = nn.Sequential(
      nn.GroupNorm(1,3),
      nn.SiLU(),
      nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
      nn.GroupNorm(8,64),
      nn.SiLU(),
      nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
    )

    self.down_blocks = nn.ModuleList([
        ConvReluBlock(layers[i], layers[i+1]) for i in range(len(layers)-1)
    ])

    self.upsample = nn.ModuleList([
        nn.ConvTranspose2d(layers[i],layers[i-1],2,2) for i in range(len(layers)-1,0,-1)
    ])

    self.up_blocks = nn.ModuleList([
        ConvReluBlock(layers[i], layers[i-1]) for i in range(len(layers)-1,0,-1)
    ])

    self.final_conv = nn.Conv2d(in_channels=64,out_channels=3,stride=1,
                                padding=0,kernel_size=1)

  def forward(self,x,t):
    states = []
    n = self.n

    t_embeds = self.pe(t).to(device)
    x = self.input_layer(x)

    for i in range(n-2):
      resdiual = self.down_blocks[i](x,t_embeds)
      states.append(resdiual)
      x = self.pool(resdiual)

    x = self.down_blocks[-1](x,t_embeds)
    states = states[::-1]

    for i in range(n-2):
      x = self.upsample[i](x)
      x = torch.cat([x,states[i]],dim=1)
      x = self.up_blocks[i](x, t_embeds)

    x = self.up_blocks[-1](x,t_embeds)
    x = self.final_conv(x)
    return x