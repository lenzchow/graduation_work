# ====== ERTPP baseline: 用 sta 训练 + 起始时刻分桶 + 长度控制采样 ======
import math, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from collections import defaultdict
import pickle, os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)

# ---------- 0) 起始时刻分桶（来自 tim_seqs 的首时刻） ----------
def build_start_time_sampler(tim_seqs, bin_minutes=10):
    """tim_seqs: List[List[abs_time_min(0..1440)]] -> (bins_left, probs)"""
    t0s = []
    for t in tim_seqs:
        if len(t)>=1:
            x = float(t[0])
            # 规范到 [0,1440)
            if x < 0: x = 0.0
            if x >= 1440: x = float(x % 1440)
            t0s.append(x)
    t0s = np.asarray(t0s, dtype=np.float64)
    nbin = int(np.ceil(1440/bin_minutes))
    edges = np.linspace(0, 1440, nbin+1)  # 左闭右开，最后包含1440
    hist, _ = np.histogram(t0s, bins=edges)
    probs = hist.astype(np.float64) + 1e-8     # 平滑
    probs = probs / probs.sum()
    return edges[:-1], probs  # 返回每个桶左边界与概率

def sample_start_time(bins_left, probs, bin_minutes):
    idx = np.random.choice(len(probs), p=probs)
    # 桶内均匀采样
    t0 = bins_left[idx] + np.random.rand() * bin_minutes
    # 裁剪到 [0,1440)
    return float(min(max(t0, 0.0), 1440.0 - 1e-6))

# ---------- 1) Dataset：用 sta=Δt（长度 L-1）与 marks（长度 L） ----------
class VarLenTPP_Sta(Dataset):
    """
    stations_list: List[List[int]]   # 长度 L
    sta_list:      List[List[float]] # Δt，长度 L-1
    训练对齐：对每个序列构造长度 L-1 的样本
        x_marks[k] = s[k]
        x_dt[k]    = (k==0 ? dt_pad0 : dt[k-1])   # 起始Δt仅当输入，不计loss
        y_marks[k] = s[k+1]
        y_dt[k]    = dt[k]                        # 真正监督是 dt[0..L-2]
    """
    def __init__(self, stations_list, sta_list, dt_pad0=0.0, min_len=2):
        assert len(stations_list) == len(sta_list)
        self.items = []
        for s, dt in zip(stations_list, sta_list):
            if len(s) < min_len or len(dt) != len(s)-1: 
                continue
            s = np.asarray(s, np.int64)
            dt = np.asarray(dt, np.float32)
            L  = len(s)
            x_marks = s[:-1]
            x_dt    = np.concatenate([[dt_pad0], dt[:-1]], axis=0)   # 补一截给输入
            y_marks = s[1:]
            y_dt    = dt.copy()                                      # 目标不含 pad0
            self.items.append((
                torch.from_numpy(x_marks).long(),
                torch.from_numpy(x_dt).float(),
                torch.from_numpy(y_marks).long(),
                torch.from_numpy(y_dt).float(),
                L-1
            ))

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate_pack(batch):
    x_marks, x_dt, y_marks, y_dt, lens = zip(*batch)
    lens = torch.tensor(lens, dtype=torch.long)
    order = torch.argsort(lens, descending=True)
    pad = nn.utils.rnn.pad_sequence
    x_marks = pad([x_marks[i] for i in order], batch_first=True, padding_value=0)
    x_dt    = pad([x_dt[i]    for i in order], batch_first=True, padding_value=0.0)
    y_marks = pad([y_marks[i] for i in order], batch_first=True, padding_value=0)
    y_dt    = pad([y_dt[i]    for i in order], batch_first=True, padding_value=0.0)
    lens    = lens[order]
    return x_marks, x_dt, y_marks, y_dt, lens

# ---------- 2) 模型 ----------
class ERTPP(nn.Module):
    def __init__(self, V, d_emb=64, d_model=128):
        super().__init__()
        self.emb = nn.Embedding(V, d_emb)
        self.proj = nn.Linear(d_emb+1, d_model)  # 拼接 log1p(dt)
        self.gru  = nn.GRU(d_model, d_model, batch_first=True)
        self.time_head = nn.Linear(d_model, 2)   # mu, log_sigma
        self.mark_head = nn.Linear(d_model, V)

    def forward(self, x_marks, x_dt, lengths):
        e = self.emb(x_marks)
        h = torch.tanh(self.proj(torch.cat([e, torch.log1p(x_dt).unsqueeze(-1)], -1)))
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=True)
        packed_h, _ = self.gru(packed)
        h, _ = pad_packed_sequence(packed_h, batch_first=True)
        params = self.time_head(h)
        mu, log_sigma = params[...,0], params[...,1].clamp(-5,5)
        sigma = torch.exp(log_sigma)
        logits = self.mark_head(h)
        return mu, sigma, logits

def lognormal_nll(mu, sigma, y):
    y = torch.clamp(y, min=1e-6)
    return 0.5*((torch.log(y)-mu)/sigma)**2 + torch.log(y*sigma*math.sqrt(2*math.pi))

# ---------- 3) 训练（pack后仅对有效步；起始Δt只在x，无y，不参与loss） ----------
def train_epoch(model, loader, opt):
    model.train(); tot_t=tot_m=n=0.0
    for x_marks, x_dt, y_marks, y_dt, lengths in loader:
        x_marks=x_marks.to(DEVICE); x_dt=x_dt.to(DEVICE)
        y_marks=y_marks.to(DEVICE); y_dt=y_dt.to(DEVICE); lengths=lengths.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        mu, sigma, logits = model(x_marks, x_dt, lengths)

        # pack targets 与输出对齐，仅有效步
        pack_y_dt    = pack_padded_sequence(y_dt,    lengths.cpu(), batch_first=True, enforce_sorted=True).data
        pack_y_marks = pack_padded_sequence(y_marks, lengths.cpu(), batch_first=True, enforce_sorted=True).data
        pack_mu      = pack_padded_sequence(mu,      lengths.cpu(), batch_first=True, enforce_sorted=True).data
        pack_sigma   = pack_padded_sequence(sigma,   lengths.cpu(), batch_first=True, enforce_sorted=True).data
        pack_logits  = pack_padded_sequence(logits,  lengths.cpu(), batch_first=True, enforce_sorted=True).data

        loss_t = lognormal_nll(pack_mu, pack_sigma, pack_y_dt).mean()
        loss_m = F.cross_entropy(pack_logits, pack_y_marks, reduction='mean')
        (loss_t + loss_m).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        B = x_marks.size(0); tot_t += float(loss_t)*B; tot_m += float(loss_m)*B; n += B
    return tot_t/n, tot_m/n

# ---------- 4) 逐条采样（先采 start_time，再累加 Δt 得到 times） ----------
@torch.no_grad()
def sample_one(model, L, start_time_sampler=None, modulo_1440=True):
    """返回 (times[L], waits[L-1], marks[L])；L>=2"""
    model.eval()
    V = model.mark_head.out_features
    # 起始时刻
    if start_time_sampler is None:
        t0 = float(np.random.rand()*1440.0)
    else:
        bins_left, probs, bin_minutes = start_time_sampler
        t0 = sample_start_time(bins_left, probs, bin_minutes)

    # 先采首 mark 与起始Δt（仅作为输入）
    start_mark = int(torch.randint(0, V, (1,)))
    dt0 = float(np.random.lognormal(0.0, 0.6))  # 只做输入不输出，可按需改成常数0
    marks=[start_mark]; dts=[dt0]
    for _ in range(L-1):
        x_marks = torch.tensor(marks, dtype=torch.long, device=DEVICE).unsqueeze(0)
        x_dt    = torch.tensor(dts,   dtype=torch.float32, device=DEVICE).unsqueeze(0)
        mu,sigma,logits = model(x_marks, x_dt, lengths=torch.tensor([len(marks)], device=DEVICE))
        mu_k, sigma_k = mu[0,-1], sigma[0,-1]
        next_dt = torch.exp(mu_k + sigma_k*torch.randn_like(mu_k)).item()
        probs = F.softmax(logits[0,-1], dim=-1)
        next_mark = torch.multinomial(probs, 1).item()
        dts.append(next_dt); marks.append(next_mark)

    # 生成完成：构造 times 与 wait
    waits = dts[1:]                              # 真正的等待时间 = 监督过的 Δt
    times = [t0]
    for w in waits:
        t = times[-1] + float(w)
        times.append(t)
    if modulo_1440:  # 映射回日内分钟
        times = [float(t % 1440.0) for t in times]
    return times, waits, marks

@torch.no_grad()
def sample_by_length_distri_with_start(model, length_distri, start_time_sampler=None, modulo_1440=True):
    """length_distri[idx]=要生成‘长度=idx’的条数；返回列表，每条含 times、waits、marks"""
    out = []
    for L, cnt in enumerate(np.asarray(length_distri).tolist()):
        if L < 2 or cnt <= 0: continue
        for _ in range(int(cnt)):
            times, waits, marks = sample_one(model, L=L, start_time_sampler=start_time_sampler, modulo_1440=modulo_1440)
            out.append({"times": times, "waits": waits, "marks": marks})
    return out