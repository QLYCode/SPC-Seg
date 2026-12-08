"""
VGAM: Volumetric-prior Guided Agent Modulation.

对应论文图中的三部分:
  (a) 增强涂鸦 -> 每个类别一个 agent token A_c (按 VASP 置信图对特征做加权池化 + 可学习类别嵌入)
  (b) 类间先验交换:  A^_i = A_i + sum_{j!=i} beta_ij A_j,  beta_ij = softmax_{j!=i} sim(A_i, A_j)
  (c) Agent attention 调制解码特征:
        V_enc = softmax(A^ K^T + B1) V ,   out = softmax(Q A^T + B2) V_enc  (+ DWConv(V))
      其中 B1, B2 是可学习的 agent bias, 最后用残差方式加回解码特征 (输出投影零初始化, 初始为恒等).

训练时 token 由 VASP 增强涂鸦构造; 没有涂鸦覆盖的像素以及推理阶段, 用 VGAM 自带辅助分割头的
预测概率 (detach) 构造, 因此推理不需要任何涂鸦. 辅助头由训练脚本用 VASP 伪标签监督 (见 aux_logits).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AgentBias(nn.Module):
    """可学习的位置偏置, 以较低分辨率存储并插值到当前特征图大小."""

    def __init__(self, heads, num_agents, size=16):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(heads, num_agents, size, size))
        nn.init.trunc_normal_(self.bias, std=0.02)

    def forward(self, h, w):
        b = F.interpolate(self.bias, size=(h, w), mode='bilinear', align_corners=False)
        return b.flatten(2)                                  # (heads, n, h*w)


class VGAM(nn.Module):
    def __init__(self, dim, num_classes, heads=4, bias_size=16, temperature=0.5):
        super().__init__()
        assert dim % heads == 0
        self.dim, self.C, self.heads = dim, num_classes, heads
        self.dh = dim // heads
        self.scale = self.dh ** -0.5
        self.temperature = temperature

        self.q = nn.Conv2d(dim, dim, 1)
        self.k = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)
        self.agent_proj = nn.Conv2d(dim, dim, 1)             # 用于池化出 token 的特征投影
        self.class_embed = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.B1 = AgentBias(heads, num_classes, bias_size)   # softmax(A K^T + B1)
        self.B2 = AgentBias(heads, num_classes, bias_size)   # softmax(Q A^T + B2)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.out = nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.aux_head = nn.Conv2d(dim, num_classes, 1)       # 辅助分割头, 提供无涂鸦时的先验
        self.aux_logits = None

    # (a) 增强涂鸦 -> agent tokens
    def encode_tokens(self, x, weight):
        feat = self.agent_proj(x).flatten(2)                 # (B, dim, N)
        w = weight.flatten(2)                                # (B, C, N)
        pooled = torch.einsum('bcn,bdn->bcd', w, feat) / (w.sum(-1, keepdim=True) + 1e-6)
        return pooled + self.class_embed.unsqueeze(0)        # (B, C, dim)

    # (b) 类间先验交换
    def exchange(self, tokens):
        t = F.normalize(tokens, dim=-1)
        sim = torch.einsum('bid,bjd->bij', t, t) / self.temperature
        eye = torch.eye(self.C, dtype=torch.bool, device=tokens.device)
        beta = torch.softmax(sim.masked_fill(eye, float('-inf')), dim=-1)    # j != i
        return tokens + torch.einsum('bij,bjd->bid', beta, tokens)

    def forward(self, x, prior=None):
        """
        x    : (B, dim, H, W) 解码特征
        prior: (B, C, H0, W0) VASP 增强涂鸦置信图 (仅训练时提供) 或 None
        """
        B, _, H, W = x.shape
        N = H * W
        logits = self.aux_head(x)
        self.aux_logits = logits
        p_self = torch.softmax(logits, dim=1).detach()
        if prior is not None:
            pr = F.interpolate(prior.to(x.dtype), size=(H, W), mode='bilinear', align_corners=False).clamp(0, 1)
            weight = pr + (1.0 - pr.sum(1, keepdim=True)).clamp(min=0) * p_self   # 涂鸦处用涂鸦, 其余用自身预测
        else:
            weight = p_self

        agents = self.exchange(self.encode_tokens(x, weight))                    # A^: (B, C, dim)

        q = self.q(x); k = self.k(x); v = self.v(x)
        h, dh = self.heads, self.dh
        qh = q.flatten(2).reshape(B, h, dh, N).transpose(-1, -2)                 # (B, h, N, dh)
        kh = k.flatten(2).reshape(B, h, dh, N).transpose(-1, -2)
        vh = v.flatten(2).reshape(B, h, dh, N).transpose(-1, -2)
        ah = agents.reshape(B, self.C, h, dh).permute(0, 2, 1, 3)                # (B, h, C, dh)

        b1 = self.B1(H, W).unsqueeze(0)                                          # (1, h, C, N)
        b2 = self.B2(H, W).transpose(-1, -2).unsqueeze(0)                        # (1, h, N, C)
        v_enc = torch.softmax(ah @ kh.transpose(-1, -2) * self.scale + b1, dim=-1) @ vh        # (B, h, C, dh)
        out = torch.softmax(qh @ ah.transpose(-1, -2) * self.scale + b2, dim=-1) @ v_enc       # (B, h, N, dh)
        out = out.transpose(-1, -2).reshape(B, self.dim, H, W) + self.dw(v)
        return x + self.out(out)
