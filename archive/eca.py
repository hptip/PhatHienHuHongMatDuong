"""One identity-initialized ECA-inspired channel gate on P3; no changes to detection head."""
import torch
from torch import nn
class ECA(nn.Module):
 def __init__(self):
  super().__init__();self.conv=nn.Conv1d(1,1,3,padding=1,bias=False);nn.init.zeros_(self.conv.weight)
 def forward(self,x):
  z=x.mean((2,3)).unsqueeze(1);a=2*torch.sigmoid(self.conv(z)).squeeze(1)[:,:,None,None];return x*a
class ECAWrapper(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.eca=ECA()
  for k in ('i','f','type','np'):
   if hasattr(base,k):setattr(self,k,getattr(base,k))
  if hasattr(self,'np'):self.np+=3
 def forward(self,x):return self.eca(self.base(x))
def attach(model):
 head=model.model[-1];f=head.f;stride=[int(s) for s in model.stride.tolist()]
 if not isinstance(f,(tuple,list)) or len(f)!=3 or stride!=[8,16,32]:raise RuntimeError(f'Expected P3/P4/P5 detection head; f={f}, stride={stride}')
 i=int(f[0]);assert 0<=i<len(model.model)-1
 if not isinstance(model.model[i],ECAWrapper):model.model[i]=ECAWrapper(model.model[i])
 return i
