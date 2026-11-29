"""
Created on Sep 15th 18:05:53 2020

Author: Qizhong Zhang

Model-based baselines: Semi-Markov Model, Hawkes Process Model, TimeGeo Model
"""

import numpy as np
import random
import math
import time
from tqdm import tqdm
from tick.hawkes import SimuHawkesExpKernels, HawkesExpKern


'''
Semi-Markov Model
'''

def truncated_exponential_samples(size, lower, upper, rate):
    uniform_samples = np.random.rand(*size)
    rate0 = np.where(rate < 1e-10, 1e-10, rate)
    truncated_samples = -np.log(1 - uniform_samples * (1 - np.exp(-rate0 * (upper - lower)))) / rate0 + lower
    return truncated_samples


# Model fitting
def SMM_fit(trajs):
    # Encode the location for each user to avoid the influence of those places not visited
    locations = np.sort(np.unique(np.concatenate([trajs[traj]['loc'] for traj in trajs])))
    trans = lambda x:np.where(locations == x)[0][0]
    detrans = lambda x:locations[x]

    max_locs = locations.shape[0]
    real_data = [np.array(list(map(trans, trajs[traj]['loc']))).astype(int) for traj in trajs]
    time_interval = [trajs[traj]['sta'] for traj in trajs]

    # Calculate the parameterss
    transfer = np.zeros((max_locs, max_locs))
    time_count = np.zeros((max_locs, max_locs))
    Lambda = np.zeros((max_locs, max_locs))

    LAMBDA = np.concatenate(time_interval).mean()

    for id, traj in enumerate(real_data):
        for i in range(traj.shape[0] - 1):
            r = traj[i]
            c = traj[i + 1]
            transfer[r, c] += 1
            time_count[r, c] += time_interval[id][i]

    # Bayesian inference
    for i in range(max_locs):
        Lambda[i, :] = (transfer[i, :] + 1) / (time_count[i, :] + 1/LAMBDA)
        transfer[i, :] = (transfer[i, :] + 0.1)
    
    return transfer, LAMBDA, Lambda, max_locs, detrans


# Model generating
def SMM_inference(max_last, transfer, LAMBDA, Lambda, max_locs, detrans):

    # Sample the first point
    Prob = np.sum(transfer, axis=0)
    Prob = Prob / sum(Prob)
    s0 = np.random.choice(max_locs, 1, p=Prob)[0]
    a1 = truncated_exponential_samples((1, ), 1, 1440, LAMBDA)
    X = {'loc': [s0], 'tim': [a1], 'sta': []}

    # Generate one trajectory given the first point
    for j in range(1, 1000):
        P = transfer[X['loc'][-1], :] 
        P[X['loc'][-1]] = 0
        P = P / sum(P) if sum(P) > 0 else np.ones_like(P) / P.shape[0]
        sj = np.random.choice(max_locs, 1, p=P)[0]
        aj = truncated_exponential_samples((1, ), 10, 1440, Lambda[X['loc'][-1], sj]).item()
        X['loc'].append(sj)
        X['tim'].append(X['tim'][-1] + aj)
        X['sta'].append(aj)
        if X['tim'][-1] >= max_last:
            break

    return {'loc': np.array(list(map(detrans, X['loc'][1:]))), 'tim': np.array(X['tim'][:-1]), 'sta': np.array(X['sta'])}


# Trajectories generation for all users
def SEMIMARKOV(data, max_last):

    Semi_Markov = {}
    gen_bar = tqdm(data)
    for user in gen_bar:
        Semi_Markov[user] = {}
        # gen_bar.set_description("SMM - Generating trajectories for user: {}".format(user))
        for i in range(7):
            transfer, LAMBDA, Lambda, max_locs, detrans = SMM_fit(data[user])
            Semi_Markov[user][i] = SMM_inference(max_last, transfer, LAMBDA, Lambda, max_locs, detrans)

    return Semi_Markov







'''
Hawkes Process
'''

# Fitting and Generating for one user


def hawkes_process(trajs, tim_size=1440, ntrajs=3):
    # 编码地点
    locations = np.sort(np.unique(np.concatenate([trajs[k]['loc'] for k in trajs])))
    if locations.size == 0 or locations.size > 200:
        return {}
    trans   = lambda x: np.where(locations == x)[0][0]
    detrans = lambda x: locations[x]

    # 训练序列
    vals = list(trajs.values())
    events     = np.concatenate([list(map(trans, t['loc'])) for t in vals])
    timestamps = np.concatenate([ (np.array(t['tim']) % tim_size) + i*tim_size
                                  for i, t in enumerate(vals)])
    # 逐类型事件时间
    train_user = [np.array([]) for _ in range(len(locations))]
    for ev, ts in zip(events, timestamps):
        train_user[ev] = np.append(train_user[ev], ts)

    # 拟合
    learner = HawkesExpKern(0.1)
    try:
        learner.fit(train_user)
    except Exception:
        return {}

    base = np.asarray(learner.baseline, dtype=float)
    if base.size == 0 or np.all(base <= 0):
        return {}
    # 防止零基线
    pos = base[base > 0]
    if pos.size:
        base = np.where(base == 0, pos.mean() / 10.0, base)
    else:
        return {}

    # 生成
    output = {}
    max_jumps = max(len(t['loc']) for t in vals)
    for _ in range(ntrajs):
        sim = SimuHawkesExpKernels(adjacency=learner.adjacency,
                                   decays=0.1, baseline=base,
                                   verbose=False, end_time=tim_size,
                                   force_simulation=True, max_jumps=max_jumps)
        sim.simulate()
        syn = sim.timestamps  # list per location index

        if sum(len(s) for s in syn) == 0:
            continue
        hawkes = np.concatenate([[[detrans(i), tm] for tm in s] for i, s in enumerate(syn) if len(s) > 0])
        hawkes = hawkes[hawkes[:, 1].argsort()]
        if hawkes.shape[0] < 2:
            continue
        # 相邻相同地点保留一次
        hawkes = hawkes[np.append(True, hawkes[1:, 0] != hawkes[:-1, 0])]
        if hawkes.shape[0] < 2:
            continue

        result = np.concatenate((hawkes[:-1, :].T, [hawkes[1:, 1] - hawkes[:-1, 1]]), axis=0).T
        output[len(output)] = {
            'loc': result[:, 0].astype(int),
            'tim': result[:, 1],
            'sta': result[:, 2]
        }
    return output


def HAWKES(data, tim_size=1440, ntrajs=3):
    Hawkes = {}
    for user, trajs in data.items():
        Hawkes[user] = hawkes_process(trajs, tim_size=tim_size, ntrajs=ntrajs)
    return Hawkes




'''
TimeGeo Model
'''

import math
import time
import random
import numpy as np


# ===== time_geo_balanced.py =====
# ===== time_geo_balanced.py =====
import os, math, random, numpy as np

# --------- 工具：分式放大，保证 0~1 合法 ----------
def _boost(q, gain):
    return (gain*q) / (gain*q + (1.0 - q) + 1e-12)

class Time_geo(object):
    """
    与你的 TimeGeo(...) 包装器兼容：
      time_geo = Time_geo(GPS[np.ix_(locations)], pop, operator=operator, simu_slot=tim_size//10)
    变更点：
      - move_gain：统一提升移动率
      - 重尾停留：Pareto 尾锁拉长 other 段
      - 无槽锁；单次随机数区间；p_t 按步索引
    """
    def __init__(self, region_input, pop_input, operator=None, p_t_raw=None,
                 pop_num=7, time_slot=10, rho=0.6, gamma=0.41, alpha=1.86,
                 n_w=5.0, beta1=2.2, beta2=4.2, simu_slot=144,
                 move_gain=1.8, rhythm_gain=0.95, k_home=0.95, k_stay=0.85, k_burst=0.70,
                 # 重尾停留：Pareto(alpha_tail, scale_tail)
                 tail_alpha=1.6, tail_scale=1.0):
        super().__init__()
        self.time_slot = int(time_slot)
        self.rho, self.gamma, self.alpha = float(rho), float(gamma), float(alpha)
        self.n_w, self.beta1, self.beta2 = float(n_w), float(beta1), float(beta2)
        self.simu_slot, self.pop_num = int(simu_slot), int(pop_num)

        self.move_gain   = float(move_gain)
        self.rhythm_gain = float(rhythm_gain)
        self.k_home, self.k_stay, self.k_burst = float(k_home), float(k_stay), float(k_burst)
        self.tail_alpha, self.tail_scale = float(tail_alpha), float(tail_scale)

        self.sample_region = np.asarray(region_input, dtype=float)
        self.region_num = self.sample_region.shape[0]

        # p_t
        target_len = 7 * 24 * 60 // self.time_slot
        if p_t_raw is None:
            for p in [f'./{operator}/rhythm.npy',
                      f'./data/operator{operator}/handled_data/rhythm.npy',
                      './data/operator0/handled_data/rhythm.npy']:
                if isinstance(p, str) and os.path.exists(p):
                    p_t_raw = np.load(p, allow_pickle=True); break
        if p_t_raw is None:
            p_t_raw = np.ones(target_len, dtype=float)
        self.p_t = self._build_week_profile(np.asarray(p_t_raw, dtype=float), target_len)

        # home
        pop_input = np.asarray(pop_input, dtype=float).clip(min=0)
        pop_input = pop_input / pop_input.sum() if pop_input.sum() > 0 else np.ones(self.region_num)/self.region_num
        self.home_location = np.random.choice(self.region_num, self.pop_num, p=pop_input)

        self.pop_info = self.trace_simulate()

    # ----- 周节律：重采样+归一+安全缩放+增益 -----
    def _build_week_profile(self, base, target_len):
        base = np.asarray(base, dtype=float).clip(min=0)
        if base.size != target_len:
            L = max(1, base.size)
            x_old = np.linspace(0, L, num=L+1, endpoint=True)
            x_new = np.linspace(0, L, num=target_len, endpoint=False)
            base = np.interp(x_new, x_old, np.r_[base, base[:1]])
        s = base.sum()
        base = base/s if s > 0 else np.ones_like(base)/base.size
        max_coeff = max(1.0, self.beta2) * self.n_w
        scale = 1.0 / (max_coeff * (base.max() + 1e-12))
        return base * 0.98 * scale * self.rhythm_gain

    def _week_len(self): return 7 * 24 * 60 // self.time_slot
    def distance(self, p1, p2): return math.hypot(float(p1[0]-p2[0]), float(p1[1]-p2[1]))
    def get_p_t_by_step(self, step_idx): return float(self.p_t[int(step_idx) % self._week_len()])

    # ----- 时间转移 -----
    def predict_next_place_time(self, p_t_value, current_location_type):
        # 原始三项
        p1 = 1.0 - self.k_home  * self.n_w  * p_t_value
        p2 = 1.0 - self.k_stay  * self.beta1 * self.n_w * p_t_value
        p3 =        self.k_burst* self.beta2 * self.n_w * p_t_value
        p1 = float(np.clip(p1, 0.0, 1.0))
        p2 = float(np.clip(p2, 0.0, 1.0))
        p3 = float(np.clip(p3, 0.0, 1.0))
        if p2 + p3 > 1.0: p3 = 1.0 - p2

        r = random.random()
        if current_location_type == 'home':
            leave0 = 1.0 - p1
            leave  = _boost(leave0, self.move_gain)
            stay   = 1.0 - leave
            return (0,0) if r <= stay else (2,1)

        # other：先决定“是否移动”，再在移动内部分配 burst vs home
        move0 = 1.0 - p2
        move  = _boost(move0, self.move_gain)
        stay  = 1.0 - move

        # 重尾停留：若落到“停留”，随机增加若干附加槽（Pareto）
        extra_slots = 0
        if r <= stay:
            if self.tail_alpha > 1.0:
                # 经典帕累托(Xm=1)：E[X]=alpha*Xm/(alpha-1)
                x = (np.random.pareto(self.tail_alpha) + 1.0) * self.tail_scale
                extra_slots = int(max(0, round(x - 1)))  # 期望≥0 的附加槽
            return (2, 0), extra_slots

        # 移动内部比例（保持原始 p3 : (1-p2-p3)）
        burst0, home0 = p3, (1.0 - p2 - p3)
        tot0 = max(burst0 + home0, 1e-12)
        w_burst = burst0 / tot0
        if r <= stay + move * w_burst:
            return (2, 1), 0
        else:
            return (0, 1), 0

    # ----- 空间 -----
    def negative_pow(self, k):
        p_k = {}
        for i, region in enumerate(k, 1): p_k[region[0]] = i ** (-self.alpha)
        tot = sum(p_k.values())
        if tot <= 0:
            u = 1.0 / max(1, len(p_k))
            for key in p_k: p_k[key] = u
        else:
            for key in p_k: p_k[key] /= tot
        return p_k

    def predict_next_place_location_simplify(self, P_new, region_history, current_region, home_region):
        rp = random.random(); prob_accum, next_region = 0, current_region
        if random.random() < P_new:
            length = {}
            for i, cen in enumerate(self.sample_region):
                if i in region_history or i == home_region or i == current_region: continue
                length[i] = self.distance(cen, self.sample_region[current_region])
            if length:
                k = sorted(length.items(), key=lambda x: x[1])
                p_k = self.negative_pow(k)
                for key in p_k:
                    prob_accum += p_k[key]
                    if prob_accum > rp:
                        next_region = key; region_history[key] = 1; break
        else:
            total = sum(region_history.values()) if region_history else 0
            if total <= 0: return home_region
            for key in region_history:
                prob_accum += region_history[key] / total
                if rp < prob_accum:
                    next_region = key; region_history[key] += 1; break
        return next_region

    def predict_next_place_location(self, region_history, current_location, home_region):
        s = len(region_history)
        p_new = self.rho * (s ** (-self.gamma)) if s > 0 else 1.0
        p_new = float(np.clip(p_new, 0.0, 1.0))
        return self.predict_next_place_location_simplify(p_new, region_history, current_location, home_region)

    # ----- 模拟：支持重尾“附加停留槽” -----
    def individual_trace_simulate(self, info, start_time, simu_slot):
        current_location_type = 'home'
        pending_extra = 0  # 剩余附加槽
        trace = [[info['home'], start_time]]
        for i in range(1, simu_slot):
            p_t_value = self.get_p_t_by_step(i)
            if pending_extra > 0 and current_location_type == 'other':
                now_type, location_change = (2, 0), 0
                pending_extra -= 1
            else:
                ret = self.predict_next_place_time(p_t_value, current_location_type)
                if isinstance(ret, tuple) and isinstance(ret[0], tuple):
                    (now_type, location_change), extra = ret
                    if extra > 0 and now_type == 2 and location_change == 0:
                        pending_extra = extra
                else:
                    now_type, location_change = ret

            cur = trace[-1][0]
            if location_change == 1:
                if now_type == 0:
                    nxt = info['home']; current_location_type = 'home'
                else:
                    nxt = self.predict_next_place_location(info['region_history'], cur, info['home'])
                    current_location_type = 'other'
                info['feature']['move_num'] += 1
                info['feature']['move_distance'] += self.distance(self.sample_region[nxt],
                                                                  self.sample_region[cur])
            else:
                nxt = cur
            now_time = start_time + i * 60 * self.time_slot
            trace.append([nxt, now_time])
        return trace

    def trace_simulate(self):
        pop_info, start_ts = [], 1621785600
        for i in range(self.pop_num):
            info = {'n_w': self.n_w, 'beta1': self.beta1, 'beta2': self.beta2,
                    'home': self.home_location[i],
                    'feature': {'move_num': 0, 'move_distance': 0},
                    'region_history': {}}
            info['trace'] = np.array(self.individual_trace_simulate(info, start_ts, self.simu_slot))
            pop_info.append(info)
        return pop_info

        

def padding(traj, tim_size):
    def intcount(seq):
        a, b = np.array(seq[:-1]), np.array(seq[1:])
        return (a == a.astype(int)) + np.ceil(b) - np.floor(a) - 1
    locs = np.concatenate(([-1], traj['loc'], [-1]))
    tims = np.concatenate(([0], traj['tim'] % tim_size, [tim_size]))
    tims[-2] = tims[-1] if (tims[-2] < tims[-3]) else tims[-2]
    return np.concatenate([[locs[i]] * int(n) for i, n in enumerate(intcount(tims))]).astype(int)

def fixed(pad_traj, slot=30):
    out = []
    x = pad_traj + 1               # -1 -> 0
    nslot = len(pad_traj) // slot
    for i in range(nslot):
        seg = x[i*slot:(i+1)*slot]
        cnt = np.bincount(seg)
        if cnt.size == 0:
            out.append(-1); continue
        if cnt.size > 0:
            cnt[0] = -1           # 忽略哨兵计数
        out.append(cnt.argmax() - 1)
    return np.array(out, dtype=int)

def to_fixed(traj, tim_size, slot=30):
    a = fixed(padding(traj, tim_size), slot)
    if np.all(a == -1):
        return np.full_like(a, 0)  # 全空槽时给个默认类
    # 前向/后向填充 -1
    # 前向
    for i in range(1, len(a)):
        if a[i] == -1:
            a[i] = a[i-1]
    # 处理开头仍为 -1 的情况
    if a[0] == -1:
        j = np.argmax(a != -1)
        a[:j] = a[j]
    return a

def to_std(traj, tim_size, detrans, time_slot=10):
    id = np.append(True, traj[1:] != traj[:-1])
    loc, tim = np.array(list(map(detrans,  traj[id]))), np.arange(0, tim_size, time_slot)[id]
    sta = np.append(tim[1:], tim_size) - tim
    return {'loc': loc, 'tim':tim, 'sta': sta}
def _segments_from_steps(step_loc, time_slot):
    seg = []
    if len(step_loc):
        cur, cnt = step_loc[0], 1
        for x in step_loc[1:]:
            if x == cur: cnt += 1
            else: seg.append(cnt * time_slot); cur, cnt = x, 1
        seg.append(cnt * time_slot)
    return seg  # 单位：分钟

def TimeGeo(data, GPS, operator, time_slot=10):
    TG = {}
    tim_size = 1440
    for uid, trajs in data.items():
        locations = np.sort(np.unique(np.concatenate([trajs[traj]['loc'] for traj in trajs])))
        trans   = lambda x: np.where(locations == x)[0][0]
        detrans = lambda x: locations[x]

        input = np.array([to_fixed({'loc': list(map(trans, traj['loc'])),
                                    'tim': traj['tim'], 'sta': traj['sta']},
                                   tim_size, time_slot) for traj in trajs.values()])

        x = input.flatten(); x = x[x >= 0]
        pop = np.bincount(x, minlength=len(locations)).astype(float)
        pop = pop/pop.sum() if pop.sum() > 0 else np.ones(len(locations))/len(locations)

        # === 用训练集节律（见 B）===
        # pt = build_week_rhythm_from_train([...], time_slot=time_slot)
        # tg = Time_geo(GPS[np.ix_(locations)], pop, operator=operator,
        #               p_t_raw=pt, simu_slot=tim_size//time_slot)
        tg = Time_geo(GPS[np.ix_(locations)], pop, operator=operator,
                      simu_slot=tim_size//time_slot)  # 若已放 rhythm.npy

        user_dict = {}
        for i, r in enumerate(tg.pop_info):
            trace = r['trace']                # shape [T, 2] -> [region_id, timestamp]
            step_loc = trace[:, 0].astype(int)
            step_tim = trace[:, 1].astype(np.int64).tolist()
            seg_sta  = _segments_from_steps(step_loc.tolist(), time_slot)

            # 空间指标仍用你现有的 to_std
            loc_std = to_std(step_loc, tim_size, detrans)
            user_dict[i] = {'loc': loc_std, 'sta': seg_sta, 'tim': step_tim}
        TG[uid] = user_dict
    return TG


def MoveSim(data, param, i):
    return {}
