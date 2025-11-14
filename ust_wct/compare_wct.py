import torch


def wct_reference(cf, sf, alpha=1.0):
    C, HW = cf.shape
    
    c_mean = torch.mean(cf, 1, keepdim=True)
    cf_centered = cf - c_mean
    
    c_cov = torch.mm(cf_centered, cf_centered.t()) / (HW - 1)
    c_u, c_e, c_v = torch.svd(c_cov, some=False)
    
    k_c = C
    for i in range(C):
        if c_e[i] < 0.00001:
            k_c = i
            break
    
    c_d = (c_e[0:k_c]).pow(-0.5)
    w_step1 = torch.mm(c_v[:, 0:k_c], torch.diag(c_d))
    w_step2 = torch.mm(w_step1, c_v[:, 0:k_c].t())
    whitened = torch.mm(w_step2, cf_centered)
    
    s_mean = torch.mean(sf, 1, keepdim=True)
    sf_centered = sf - s_mean
    
    s_cov = torch.mm(sf_centered, sf_centered.t()) / (sf.size(1) - 1)
    s_u, s_e, s_v = torch.svd(s_cov, some=False)
    
    k_s = C
    for i in range(C):
        if s_e[i] < 0.00001:
            k_s = i
            break
    
    s_d = (s_e[0:k_s]).pow(0.5)
    c_step1 = torch.mm(s_v[:, 0:k_s], torch.diag(s_d))
    c_step2 = torch.mm(c_step1, s_v[:, 0:k_s].t())
    colored = torch.mm(c_step2, whitened)
    
    cs_features = colored + s_mean
    
    target_features = alpha * cs_features + (1.0 - alpha) * cf
    
    return target_features


def wct_current(cf, sf, alpha=1.0):
    C, HW = cf.shape
    
    c_mean = torch.mean(cf, 1, keepdim=True)
    cf_centered = cf - c_mean
    
    c_cov = torch.mm(cf_centered, cf_centered.t()) / (HW - 1)
    c_e, c_v = torch.linalg.eigh(c_cov)
    
    k_c = C
    for i in range(C):
        if c_e[i] < 0.00001:
            k_c = i
            break
    
    c_d = (c_e[k_c:]).pow(-0.5)
    w_step1 = torch.mm(c_v[:, k_c:], torch.diag(c_d))
    w_step2 = torch.mm(w_step1, c_v[:, k_c:].t())
    whitened = torch.mm(w_step2, cf_centered)
    
    s_mean = torch.mean(sf, 1, keepdim=True)
    sf_centered = sf - s_mean
    
    s_cov = torch.mm(sf_centered, sf_centered.t()) / (sf.size(1) - 1)
    s_e, s_v = torch.linalg.eigh(s_cov)
    
    k_s = C
    for i in range(C):
        if s_e[i] < 0.00001:
            k_s = i
            break
    
    s_d = (s_e[k_s:]).pow(0.5)
    c_step1 = torch.mm(s_v[:, k_s:], torch.diag(s_d))
    c_step2 = torch.mm(c_step1, s_v[:, k_s:].t())
    colored = torch.mm(c_step2, whitened)
    
    cs_features = colored + s_mean
    
    target_features = alpha * cs_features + (1.0 - alpha) * cf
    
    return target_features


torch.manual_seed(42)
cf = torch.randn(8, 100).double()
sf = torch.randn(8, 100).double()

out_ref = wct_reference(cf, sf, alpha=1.0)
out_cur = wct_current(cf, sf, alpha=1.0)

print("Difference (MSE):", torch.nn.functional.mse_loss(out_ref, out_cur).item())

