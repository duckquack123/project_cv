
import torch

def reference_wct(cf, sf, alpha=1.0):
    cf = cf.double()
    c_channels, c_width, c_height = cf.size(0), cf.size(1), cf.size(2)
    cfv = cf.view(c_channels, -1)
    
    c_mean = torch.mean(cfv, 1)
    c_mean = c_mean.unsqueeze(1).expand_as(cfv)
    cfv = cfv - c_mean
    
    c_covm = torch.mm(cfv, cfv.t()).div((c_width * c_height) - 1)
    c_u, c_e, c_v = torch.svd(c_covm, some=False)
    
    k_c = c_channels
    for i in range(c_channels):
        if c_e[i] < 0.00001:
            k_c = i
            break
    
    c_d = (c_e[0:k_c]).pow(-0.5)
    w_step1 = torch.mm(c_v[:, 0:k_c], torch.diag(c_d))
    w_step2 = torch.mm(w_step1, (c_v[:, 0:k_c].t()))
    whitened = torch.mm(w_step2, cfv)
    
    sf = sf.double()
    _, s_width, s_height = sf.size(0), sf.size(1), sf.size(2)
    sfv = sf.view(c_channels, -1)
    
    s_mean = torch.mean(sfv, 1)
    s_mean = s_mean.unsqueeze(1).expand_as(sfv)
    sfv = sfv - s_mean
    
    s_covm = torch.mm(sfv, sfv.t()).div((s_width * s_height) - 1)
    s_u, s_e, s_v = torch.svd(s_covm, some=False)
    
    s_k = c_channels
    for i in range(c_channels):
        if s_e[i] < 0.00001:
            s_k = i
            break
    
    s_d = (s_e[0:s_k]).pow(0.5)
    c_step1 = torch.mm(s_v[:, 0:s_k], torch.diag(s_d))
    c_step2 = torch.mm(c_step1, s_v[:, 0:s_k].t())
    colored = torch.mm(c_step2, whitened)
    
    cs_features = colored + s_mean.resize_as_(colored)
    cs_features = cs_features.view_as(cf)
    
    target_features = alpha * cs_features + (1.0 - alpha) * cf
    
    return target_features.float().unsqueeze(0)

print("Reference implementation uses:")
print("1. torch.svd (descending eigenvalues)")
print("3. eps=0.00001 threshold")
print("\nOur implementation might have:")
print("- Different eigenvalue ordering (eigh gives ascending)")
