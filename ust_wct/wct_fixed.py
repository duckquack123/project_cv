import torch


def wct_transform(content_feat, style_feat, alpha=1.0, eps=1e-5):
    if content_feat.dim() == 4:
        content_feat = content_feat.squeeze(0)
    if style_feat.dim() == 4:
        style_feat = style_feat.squeeze(0)
    
    content_feat = content_feat.double()
    style_feat = style_feat.double()
    
    c_channels, c_width, c_height = content_feat.size(0), content_feat.size(1), content_feat.size(2)
    cfv = content_feat.view(c_channels, -1)
    
    c_mean = torch.mean(cfv, 1)
    c_mean = c_mean.unsqueeze(1).expand_as(cfv)
    cfv = cfv - c_mean
    
    c_covm = torch.mm(cfv, cfv.t()).div((c_width * c_height) - 1)
    c_u, c_e, c_v = torch.svd(c_covm, some=False)
    
    k_c = c_channels
    for i in range(c_channels):
        if c_e[i] < eps:
            k_c = i
            break
    
    c_d = (c_e[0:k_c]).pow(-0.5)
    w_step1 = torch.mm(c_v[:, 0:k_c], torch.diag(c_d))
    w_step2 = torch.mm(w_step1, (c_v[:, 0:k_c].t()))
    whitened = torch.mm(w_step2, cfv)
    
    style_feat = style_feat.double()
    _, s_width, s_height = style_feat.size(0), style_feat.size(1), style_feat.size(2)
    sfv = style_feat.view(c_channels, -1)
    
    s_mean = torch.mean(sfv, 1)
    s_mean = s_mean.unsqueeze(1).expand_as(sfv)
    sfv = sfv - s_mean
    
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
    
    cs_features = colored + s_mean.resize_as_(colored)
    cs_features = cs_features.view_as(content_feat)
    
    ccsf = alpha * cs_features + (1.0 - alpha) * content_feat
    
    return ccsf.float()


def wct(f_c: torch.Tensor, f_s: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    squeeze_output = False
    if f_c.dim() == 3:
        f_c = f_c.unsqueeze(0)
        squeeze_output = True
    if f_s.dim() == 3:
        f_s = f_s.unsqueeze(0)
    
    B = f_c.size(0)
    results = []
    for i in range(B):
        content_single = f_c[i]
        style_single = f_s[i] if i < f_s.size(0) else f_s[0]
        transformed = wct_transform(content_single, style_single, alpha)
        results.append(transformed)
    
    output = torch.stack(results, dim=0)
    if squeeze_output:
        output = output.squeeze(0)
    return output
