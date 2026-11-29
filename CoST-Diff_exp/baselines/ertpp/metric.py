import numpy as np
import pandas as pd
from collections import Counter
import scipy.stats
from scipy.stats import entropy

import pickle
def load_bs_pkl(operator):
    # 打开文件并加载数据
    with open(f'../../signalingtraj/preprocess_data/handled_data/op{operator[-1]}/bs.pkl', 'rb') as f:
        bs = pickle.load(f)
    return bs

import json

def load_and_convert_ids_to_areacodes(nested_ids, json_path, default=-1, strict=False):
    """
    nested_ids: [[id1,id2,...],[...],...]
    json_path : 映射文件路径（id -> areacode）
    default   : 缺失映射时的填充值；strict=True 时抛 KeyError
    return    : (同结构的 areacode 列表, 缺失数量)
    """
    with open(json_path, "r", encoding="utf-8") as f:
        id2area_raw = json.load(f)
    # 统一键为字符串，避免 1 vs "1" 不匹配
    id2area = {str(k): v for k, v in id2area_raw.items()}

    miss = 0
    out = []
    for seq in nested_ids:
        mapped = []
        for x in seq:
            key = str(x)
            if key in id2area:
                mapped.append(id2area[key])
            else:
                if strict:
                    raise KeyError(f"ID 未在映射中: {x}")
                miss += 1
                mapped.append(default)
        out.append(mapped)
    return out, miss
    
# f_jsd
def get_topk_visits_f(trajs, k):
    topk_visits_loc = []
    topk_visits_freq = []
    for traj in trajs:
        topk = Counter(traj).most_common(k)
        for i in range(len(topk), k):
            # supplement with (loc=-1, freq=0)
            topk += [(-1, 0)]
        loc = [l for l, _ in topk]
        freq = [f for _, f in topk]
        loc = np.array(loc, dtype=int)
        # freq = np.array(freq, dtype=float) / trajs.shape[1]
        freq = np.array(freq, dtype=float) / len(traj)
        topk_visits_loc.append(loc)
        topk_visits_freq.append(freq)
    topk_visits_loc = np.array(topk_visits_loc, dtype=int)
    topk_visits_freq = np.array(topk_visits_freq, dtype=float)
    # print(topk_visits_loc)
    return topk_visits_loc, topk_visits_freq

def get_overall_topk_visits_freq(trajs, k):
        topk_visits_loc, topk_visits_freq = get_topk_visits_f(trajs, k)
        mn = np.mean(topk_visits_freq, axis=0)
        return mn / np.sum(mn), topk_visits_loc

#l_jsd
def get_visits(trajs,max_locs):
        """
        get probability distribution of visiting all locations
        :param trajs:
        :return:
        """
        visits = np.zeros(shape=(max_locs), dtype=float)
        for traj in trajs:
            for t in traj:
                visits[t] += 1
        visits = visits / np.sum(visits)
        return visits
    
def get_topk_visits_l(visits, K):
        """
        get top-k visits and the corresponding locations
        :param trajs:
        :param K:
        :return:
        """
        locs_visits = [[i, visits[i]] for i in range(visits.shape[0])]
        locs_visits.sort(reverse=True, key=lambda d: d[1])
        topk_locs = [locs_visits[i][0] for i in range(K)]
        topk_probs = [locs_visits[i][1] for i in range(K)]
        return np.array(topk_probs), topk_locs
    
#p_jsd
# def get_periodicity(trajs, length):
#         """
#         stat how many repetitions within a single trajectory
#         :param trajs:
#         :return:
#         """
#         reps = []
#         for traj in trajs:
#             reps.append(float(len(set(traj)))/ length )
#         reps = np.array(reps, dtype=float)
#         return reps

def get_periodicity(trajs):
    """
    stat how many repetitions within a single trajectory
    :param trajs:
    :return:
    """
    reps = []
    for traj in trajs:
        # 计算每个轨迹中不同元素的比例
        reps.append(float(len(set(traj))) / len(traj))
    reps = np.array(reps, dtype=float)
    return reps

#in common
def arr_to_distribution(arr, min, max, bins):
    """
    convert an array to a probability distribution
    :param arr: np.array, input array
    :param min: float, minimum of converted value
    :param max: float, maximum of converted value
    :param bins: int, number of bins between min and max
    :return: np.array, output distribution array
    """
    distribution, base = np.histogram(
        arr, np.arange(
            min, max, float(
                max - min) / bins))
    return distribution, base[:-1]

def get_js_divergence(p1, p2):
    """
    calculate the Jensen-Shanon Divergence of two probability distributions
    :param p1:
    :param p2:
    :return:
    """
    # normalize
    p1 = p1 / (p1.sum()+1e-14)
    p2 = p2 / (p2.sum()+1e-14)
    m = (p1 + p2) / 2
    js = 0.5 * scipy.stats.entropy(p1, m) + \
        0.5 * scipy.stats.entropy(p2, m)
    return js


def calculate_jsd(p, q):
    """
    计算两个概率分布之间的Jensen - Shannon散度
    :param p: 第一个概率分布
    :param q: 第二个概率分布
    :return: JSD值
    """
    m = 0.5 * (p + q)
    jsd = 0.5 * (entropy(p, m) + entropy(q, m))
    return jsd

def get_base_station_distribution(trajectories):
    """
    统计所有轨迹数据中每个基站的分布概率
    :param trajectories: 轨迹数据列表，每个元素是一条轨迹
    :return: 基站分布概率数组
    """
    all_points = [point for trajectory in trajectories for point in trajectory]
    unique, counts = np.unique(all_points, return_counts=True)
    probabilities = counts / len(all_points)
    return unique, probabilities

def align_distributions(unique1, probs1, unique2, probs2):
    """
    对齐两个概率分布，确保它们的长度相同
    :param unique1: 第一个分布中出现的唯一基站ID数组
    :param probs1: 第一个分布的基站分布概率数组
    :param unique2: 第二个分布中出现的唯一基站ID数组
    :param probs2: 第二个分布的基站分布概率数组
    :return: 对齐后的概率分布
    """
    all_unique = np.unique(np.concatenate([unique1, unique2]))
    p_aligned = np.zeros(len(all_unique))
    q_aligned = np.zeros(len(all_unique))
    for i, base_station in enumerate(all_unique):
        if base_station in unique1:
            index = np.where(unique1 == base_station)[0][0]
            p_aligned[i] = probs1[index]
        if base_station in unique2:
            index = np.where(unique2 == base_station)[0][0]
            q_aligned[i] = probs2[index]
    return p_aligned, q_aligned

# ---------- 工具 ----------
def _flatten(xss):
    return np.concatenate([np.asarray(x).ravel() for x in xss if len(x) > 0]) if xss else np.array([])

def _move_times_of_day(tim_lists, sta_lists, loc_lists=None, tim_size=1440):
    """
    返回换站发生的日内时刻 ∈[0,1)。
    兼容 len(sta)==len(tim)（末段到日末）或 len(tim)==len(sta)+1（常见生成）。
    严格对齐 dep 与 loc 的转移数，避免掩码长度不匹配。
    """
    out = []
    L = len(tim_lists)
    for k in range(L):
        tim = np.asarray(tim_lists[k], dtype=float)
        sta = np.asarray(sta_lists[k], dtype=float) if k < len(sta_lists) else np.array([], dtype=float)
        if tim.size == 0 or sta.size == 0:
            continue

        # 对齐有效段数：n 个停留 → n 个段末时刻
        trim_last = 1 if sta.size == tim.size else 0
        n = min(sta.size, tim.size - trim_last)
        if n <= 0:
            continue

        dep = tim[:n] + sta[:n]  # 段末时刻（分钟绝对值）

        # 仅统计位置变化边界（可选）
        if loc_lists is not None and k < len(loc_lists):
            loc = np.asarray(loc_lists[k], dtype=int)
            # 与 dep 对齐：最多有 m 个转移
            m = min(dep.size, max(0, loc.size - 1))
            if m > 0:
                mask = (loc[:m] != loc[1:m+1])
                dep = dep[:m][mask]
            else:
                dep = dep[:0]  # 空

        if dep.size:
            out.append((dep % tim_size) / tim_size)

    return np.concatenate(out) if out else np.array([], dtype=float)


def _daily_active_span_hours(tim_lists, tim_size=1440):
    """每日活跃跨度（小时）。"""
    spans = []
    for tim in tim_lists:
        t = np.asarray(tim, float)
        if t.size == 0: 
            continue
        day = (t // tim_size).astype(int)
        for d in np.unique(day):
            td = t[day == d] % tim_size
            if td.size >= 2:
                spans.append((td.max() - td.min()) / 60.0)
    return np.array(spans, float)

def _safe_jsd_from_array(arr_a, arr_b, lo, hi, bins, arr_to_distribution, get_js_divergence):
    if arr_a.size == 0 or arr_b.size == 0:
        return np.nan
    a_dist, _ = arr_to_distribution(arr_a, lo, hi, bins)
    b_dist, _ = arr_to_distribution(arr_b, lo, hi, bins)
    return get_js_divergence(a_dist, b_dist)

import numpy as np
from collections import defaultdict
import random

def calc_stay_mse(real_tim, real_sta, gen_tim, gen_sta, slot=60):
    def slot_avg_wait(tim_list, sta_list):
        k = 1440 // slot
        sums = np.zeros(k); cnts = np.zeros(k)
        for t, w in zip(tim_list, sta_list):
            t = np.asarray(t); w = np.asarray(w)
            if len(t) <= 1 or len(w) == 0:
                continue
            s = ((t[:-1] % 1440) // slot).astype(int)
            m = min(len(s), len(w))            # 严格对齐
            for si, wi in zip(s[:m], w[:m]):
                sums[si] += wi; cnts[si] += 1
        avg = np.zeros_like(sums, dtype=float)
        nz = cnts > 0
        avg[nz] = sums[nz] / cnts[nz]
        return avg, cnts

    avg_r, cnt_r = slot_avg_wait(real_tim, real_sta)
    avg_g, cnt_g = slot_avg_wait(gen_tim,  gen_sta)

    mask = (cnt_r > 0) & (cnt_g > 0)        # 两侧均有样本
    if not mask.any():
        return float('nan')
    return float(np.mean((avg_r[mask] - avg_g[mask])**2))

def _traj_len(tim, sta):
    return len(sta)                          # 以等待序列长度为准

def select_real_subset_by_gen_lengths(real_tim, real_sta, gen_tim, gen_sta, seed=0, replace=True):
    rng = random.Random(seed)
    real_buckets = defaultdict(list)
    for i, (t, s) in enumerate(zip(real_tim, real_sta)):
        real_buckets[_traj_len(t, s)].append(i)

    gen_need = defaultdict(int)
    for t, s in zip(gen_tim, gen_sta):
        gen_need[_traj_len(t, s)] += 1

    chosen_idx = []
    info = {}
    for L, need in gen_need.items():
        pool = real_buckets.get(L, [])
        have = len(pool)
        info[L] = {"need": need, "have": have, "picked": 0, "replaced": False}
        if have == 0:
            continue
        if replace:
            picks = [rng.choice(pool) for _ in range(need)]
            info[L]["picked"] = len(picks)
            info[L]["replaced"] = (need > have)
        else:
            k = min(need, have)
            picks = rng.sample(pool, k)
            info[L]["picked"] = k
        chosen_idx.extend(picks)

    r_tim_sel = [real_tim[i] for i in chosen_idx]
    r_sta_sel = [real_sta[i] for i in chosen_idx]
    return r_tim_sel, r_sta_sel, info

def calc_stay_mse_matched(real_tim, real_sta, gen_tim, gen_sta, slot=60, seed=0, replace=True):
    r_tim_sel, r_sta_sel, info = select_real_subset_by_gen_lengths(
        real_tim, real_sta, gen_tim, gen_sta, seed=seed, replace=replace
    )
    mse = calc_stay_mse(r_tim_sel, r_sta_sel, gen_tim, gen_sta, slot=slot)
    return mse, info

# 统一入口：只输出一个指标（MSE）
def time_mse(real_tim, real_sta, gen_tim, gen_sta, slot=60, matched=False, seed=0, replace=True):
    if matched:
        r_tim_sel, r_sta_sel, _ = select_real_subset_by_gen_lengths(
            real_tim, real_sta, gen_tim, gen_sta, seed=seed, replace=replace
        )
        return calc_stay_mse(r_tim_sel, r_sta_sel, gen_tim, gen_sta, slot=slot)
    else:
        return calc_stay_mse(real_tim, real_sta, gen_tim, gen_sta, slot=slot)


# ---------- 指标1：停留时长分布 ----------
def stay_duration_jsd(sta_real, sta_gen, arr_to_distribution, get_js_divergence):
    r = _flatten([[x for x in s if x > 0] for s in sta_real])
    g = _flatten([[x for x in s if x > 0] for s in sta_gen])
    # log 刻度更稳
    r_log = np.log10(r + 1e-6) if r.size else r
    g_log = np.log10(g + 1e-6) if g.size else g
    lo = float(min(r_log.min(), g_log.min())) if r_log.size and g_log.size else 0.0
    hi = float(max(r_log.max(), g_log.max())) if r_log.size and g_log.size else 1.0
    return _safe_jsd_from_array(r_log, g_log, lo, hi, 100, arr_to_distribution, get_js_divergence)

# ---------- 指标2：换站“日内时刻”分布 ----------
def move_time_of_day_jsd(tim_real, sta_real, tim_gen, sta_gen,
                         arr_to_distribution, get_js_divergence,
                         tim_size=1440, slot_bins=144, loc_real=None, loc_gen=None):
    r_tod = _move_times_of_day(tim_real, sta_real, loc_real, tim_size)
    g_tod = _move_times_of_day(tim_gen,  sta_gen,  loc_gen,  tim_size)
    return _safe_jsd_from_array(r_tod, g_tod, 0.0, 1.0, slot_bins, arr_to_distribution, get_js_divergence)

# ---------- 指标3：每日活跃时长分布 ----------
def daily_active_hours_jsd(tim_real, tim_gen, arr_to_distribution, get_js_divergence,
                           tim_size=1440):
    r = _daily_active_span_hours(tim_real, tim_size)
    g = _daily_active_span_hours(tim_gen,  tim_size)
    hi = float(max(r.max(), g.max())) if r.size and g.size else 1.0
    return _safe_jsd_from_array(r, g, 0.0, hi, 50, arr_to_distribution, get_js_divergence)

# ---------- 一键计算（返回 dict） ----------
def compute_time_metrics(sta_real, tim_real, sta_gen, tim_gen,
                         arr_to_distribution, get_js_divergence,
                         tim_size=1440, slot_bins=144, loc_real=None, loc_gen=None):

    stay = stay_duration_jsd(sta_real, sta_gen, arr_to_distribution, get_js_divergence)
    move = move_time_of_day_jsd(tim_real, sta_real, tim_gen, sta_gen,
                                                 arr_to_distribution, get_js_divergence,
                                                 tim_size, slot_bins, loc_real, loc_gen)
    
    mse = time_mse(tim_real, sta_real, tim_gen, sta_gen, slot=60, matched=True)

    
    return stay, move, mse


import numpy as np
from scipy.spatial.distance import jensenshannon

def flatten_2d_array(arr):
    """
    将二维数组展平为一维数组
    arr: List[List[int]]
    return: List[int]
    """
    return [item for sublist in arr for item in sublist]

def get_area_code_distribution(area_codes):
    """
    计算 areacode 的分布概率
    area_codes: List[int]
    return: ndarray, 概率分布
    """
    unique_codes, counts = np.unique(area_codes, return_counts=True)
    total = len(area_codes)
    if total == 0:
        return np.zeros_like(unique_codes, dtype=float)
    return counts / total

def calculate_jsd_for_area_codes(list1, list2):
    """
    计算两个二维数组中 areacode 分布的 Jensen-Shannon 散度
    list1, list2: List[List[int]]
    return: float, JSD 值
    """
    flat_list1 = flatten_2d_array(list1)
    flat_list2 = flatten_2d_array(list2)

    # 合并两个数组中的所有唯一 areacode
    all_unique_codes = np.unique(flat_list1 + flat_list2)

    # 分别计算两个数组中 areacode 的分布
    dist1 = get_area_code_distribution(flat_list1)
    dist2 = get_area_code_distribution(flat_list2)

    # 确保两个分布的长度相同
    def align_distribution(dist, all_codes, current_codes):
        aligned = []
        for code in all_codes:
            if code in current_codes:
                index = np.where(current_codes == code)[0][0]
                aligned.append(dist[index])
            else:
                aligned.append(0)
        return np.array(aligned)

    unique_codes1 = np.unique(flat_list1)
    unique_codes2 = np.unique(flat_list2)

    dist1_aligned = align_distribution(dist1, all_unique_codes, unique_codes1)
    dist2_aligned = align_distribution(dist2, all_unique_codes, unique_codes2)

    # 计算 JSD 散度
    jsd = jensenshannon(dist1_aligned, dist2_aligned)
    return jsd

def evaluation(operator, data_index_test, sta_test, tim_test, data_index_gen, sta_gen, tim_gen):
    '''
        operator: 当前训练的是哪个运营商的数据,格式为: operator0, operator1, operator3
        data数据:格式为[[1,2,3],[1,2,2,2],[1,3,4]]
            data_index_test: 测试集基站ID
            sta_test: 测试集等待时间
            tim_test: 测试集到达时间
            data_index_gen: 模型生成的基站ID
            sta_gen: 模型生成等待时间
            tim_gen: 模型生成到达时间
    '''
    bs = load_bs_pkl(operator)
    # with open(f'../signalingtraj/preprocess_data/handled_data/op{operator[-1]}/bs.pkl', 'rb') as f:
    #     bs = pickle.load(f)
    numPoint = len(bs)
    
    f1,loc1 = get_overall_topk_visits_freq(data_index_gen, 100)
    f2,loc2 = get_overall_topk_visits_freq(data_index_test, 100)

    res = {}

    # Dailyloc
    test_reps = get_periodicity(data_index_test)
    gene_reps = get_periodicity(data_index_gen)
    test_dist, _ = arr_to_distribution(test_reps, 0, 1, 10)
    gene_dist, _ = arr_to_distribution(gene_reps, 0, 1, 10)
    # test_dist, _ = arr_to_distribution(test_reps,min([min(f1),min(f2)]),max([max(f1),max(f2)]),100)
    # gene_dist, _ = arr_to_distribution(gene_reps,min([min(f1),min(f2)]),max([max(f1),max(f2)]),100)
    p_jsd = get_js_divergence(test_dist, gene_dist) # 每个用户每天访问的位置数
    print("Dailyloc",p_jsd)
    res["Dailyloc"] = p_jsd

    # G-rank
    f1,loc1 = get_overall_topk_visits_freq(data_index_gen, 100)
    f2,loc2 = get_overall_topk_visits_freq(data_index_test, 100)
    l1 =  get_visits(data_index_test,numPoint)
    l2 =  get_visits(data_index_gen,numPoint)
    l1_dist, _ = get_topk_visits_l(l1, 100)
    l2_dist, _ = get_topk_visits_l(l2, 100)
    l1_dist_distribution, _ = arr_to_distribution(l1_dist,0,0.01,100)
    l2_dist_distribution, _ = arr_to_distribution(l2_dist,0,0.01,100)
    l_jsd = get_js_divergence(l1_dist_distribution, l2_dist_distribution) # 前100名地点的访问频率
    print("G-rank",l_jsd)
    res["G-rank"] = l_jsd

     # I-rank
    f1,loc1 = get_overall_topk_visits_freq(data_index_gen, 100)
    f2,loc2 = get_overall_topk_visits_freq(data_index_test, 100)
    f1_dist, _ = arr_to_distribution(f1,0,1,100)
    f2_dist, _ = arr_to_distribution(f2,0,1,100)
    f_jsd = get_js_divergence(f1_dist, f2_dist) # 个人版本的-前100名地点的访问频率
    print('I-rank',f_jsd)
    res["I-rank"] = f_jsd
    
    # Areacode
    json_path = f"../../signalingtraj/data/operator{operator[-1]}/extra_file/index_areacode_dict.json"
    gen_area, miss_g = load_and_convert_ids_to_areacodes(data_index_gen,  json_path, default=-1, strict=False)
    test_area, miss_t = load_and_convert_ids_to_areacodes(data_index_test, json_path, default=-1, strict=False)
    jsd_value = calculate_jsd_for_area_codes(test_area, gen_area)

    print("Areacode", jsd_value)
    res["Areacode"] = jsd_value

    stay, move, mse = compute_time_metrics(sta_test, tim_test, sta_gen, tim_gen,
                                  arr_to_distribution, get_js_divergence,
                                  tim_size=1440, slot_bins=144,
                                  loc_real=data_index_test, loc_gen=data_index_gen)
    print("stay", stay)
    print("move", move)
    print("mse", mse)
    res["stay"] = stay
    res["move"] = move
    res["mse"] = mse

    print(res)