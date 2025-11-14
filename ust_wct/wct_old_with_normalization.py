import torch
import torch.nn.functional as F


def wct(f_c: torch.Tensor, f_s: torch.Tensor, alpha: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    squeeze_output = False
    if f_c.dim() == 3:
        f_c = f_c.unsqueeze(0)
        squeeze_output = True
    if f_s.dim() == 3:
        f_s = f_s.unsqueeze(0)
    
    B, C, H_c, W_c = f_c.shape
    _, C_s, H_s, W_s = f_s.shape
    assert C == C_s, f"Channel mismatch: content={C}, style={C_s}"
    
    f_c = f_c.double()
    f_s = f_s.double()
    
    results = []
    for b in range(B):
        cf = f_c[b]
        sf = f_s[b] if b < f_s.size(0) else f_s[0]
        
        c_channels, c_width, c_height = cf.size(0), cf.size(1), cf.size(2)
        cfv = cf.view(c_channels, -1)
        
        c_mean = torch.mean(cfv, 1)
        c_mean_expanded = c_mean.unsqueeze(1).expand_as(cfv)
        cfv = cfv - c_mean_expanded
        
        c_covm = torch.mm(cfv, cfv.t()).div((c_width * c_height) - 1)
        
        c_u, c_e, c_v = torch.svd(c_covm, some=False)
        
        k_c = c_channels
        for i in range(c_channels):
            if c_e[i] < eps:
                k_c = i
                break
        
        c_d = (c_e[0:k_c]).pow(-0.5)
        
        w_step1 = torch.mm(c_v[:, 0:k_c], torch.diag(c_d))
        w_step2 = torch.mm(w_step1, c_v[:, 0:k_c].t())
        whitened = torch.mm(w_step2, cfv)
        
        sf = sf.double()
        _, s_width, s_height = sf.size(0), sf.size(1), sf.size(2)
        sfv = sf.view(c_channels, -1)
        
        s_mean = torch.mean(sfv, 1)
        s_mean_expanded = s_mean.unsqueeze(1).expand_as(sfv)
        sfv = sfv - s_mean_expanded
        
        s_covm = torch.mm(sfv, sfv.t()).div((s_width * s_height) - 1)
        
        s_u, s_e, s_v = torch.svd(s_covm, some=False)
        
        s_k = c_channels
        for i in range(c_channels):
            if s_e[i] < eps:
                s_k = i
                break
        
        s_d = (s_e[0:s_k]).pow(0.5)
        
        c_step1 = torch.mm(s_v[:, 0:s_k], torch.diag(s_d))
        c_step2 = torch.mm(c_step1, s_v[:, 0:s_k].t())
        colored = torch.mm(c_step2, whitened)
        
        cs_features = colored + s_mean.unsqueeze(1).expand_as(colored)
        cs_features = cs_features.view_as(cf)
        
        target_features = alpha * cs_features + (1.0 - alpha) * cf
        
        results.append(target_features)
    
    output = torch.stack(results, dim=0).float()
    
    if squeeze_output:
        output = output.squeeze(0)
    
    return output
