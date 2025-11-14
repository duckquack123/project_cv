import torch

content = torch.randn(3, 10, 10)
style = torch.randn(3, 10, 10)



C, H, W = content.size()
cf = content.view(C, -1)
sf = style.view(C, -1)

c_mean = cf.mean(1, keepdim=True)
cf_centered = cf - c_mean
c_cov = torch.mm(cf_centered, cf_centered.t()) / (H*W - 1)
c_e, c_v = torch.linalg.eigh(c_cov)
print("Content eigenvalues (ascending):", c_e[:5], "...")


