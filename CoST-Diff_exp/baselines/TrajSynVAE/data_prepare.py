"""
Created on Sep 15th 18:05:53 2020

Author: Qizhong Zhang
15641
Data Preparation
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class MYDATA(Dataset):

    def __init__(self, NAME, LOCATION_MODE) -> None:
        super().__init__()

        # preliminary attributes
        self.MIN_LEN = 5
        self.TIME_MIN = 1
        self.tim_size = 1440
        self.infer_maxlast = 1440

        self.LOCATION_MODE = str(LOCATION_MODE)
        DIVIDE = {'0':0.003, '1':0.01, '2':0.03}
        self.DIVIDE_LEVEL = DIVIDE[self.LOCATION_MODE]
 
        if NAME == 'operator0':
            self.NAME = NAME
            self.PATH = './data_vae/' + self.NAME + '/' 
        if NAME == 'operator1':
            self.NAME = NAME
            self.PATH = './data_vae/' + self.NAME + '/' 
        if NAME == 'operator3':
            self.NAME = NAME
            self.PATH = './data_vae/' + self.NAME + '/' 

        # Load or pre-process
        self.EXIST = self.loaddata()
        if not self.EXIST:
            if NAME in ['operator0', 'operator1', 'operator3']:
                Data = self.dfprepare_operator()
            self.DATA = self.preprocess(Data)

        # Attributes preparation
        self.attrprepare()

        self.REFORM = {}
        self.GENDATA = []


    def dfprepare_operator(self):
        """
        信令(三运营商)专用读取，严格对齐 dfprepare_ISP 的流程与字段：
        - 产出 D[['usr','loc','tim','sta']]
        - 设置 self.GPS, self.POI, self.D
        - LOCATION_MODE=='0' 用原小区索引；否则按网格重映射
        依赖文件位于 self.PATH：
          data_{op}.pkl        # {uid:{tid:{'loc','tim','sta'}}}, tim为[0,1440)分钟
          uli2idx_{op}.json    # {c_uli -> idx}（用于对齐基站表）
          base_station_{op}.csv# 含列 c_uli,c_lon,c_lat
        """
        import json, pickle, os, pandas as pd
    
        # —— 运营商标识：'0' / '1' / '3'（来自 self.NAME == 'operator0/1/3'）
        op = self.NAME[-1]

        # —— 1) 读取轨迹字典，展平成长表（与 ISP 一致的列名）

        data_pkl = os.path.join(self.PATH, f'traj.pkl')
        with open(data_pkl, 'rb') as f:
            traj_dict = pickle.load(f)  # {uid:{tid:{loc,tim,sta}}}
    
        # 连续整型用户ID
        uid2int = {uid:i for i, uid in enumerate(traj_dict.keys())}
        rows = []
        for uid, trajs in traj_dict.items():
            u = uid2int[uid]
            # 将不同 tid 视作不同“天”，tim 加天偏移（1440 分钟）
            for day_off, tid in enumerate(sorted(trajs.keys())):
                tr = trajs[tid]

                L = int(len(tr['loc']))
                assert L == len(tr['tim']), "loc 与 tim 必须与 tim 等长"

                
                loc = np.asarray(tr['loc'], dtype=int)
                tim = np.asarray(tr['tim'], dtype=float) + day_off * self.tim_size
                
                
                sta = np.asarray(tr['sta'], dtype=float)
                if len(sta) == L - 1:
                    sta = np.concatenate([sta, [0.0]])
                elif len(sta) < L - 1:
                    sta = np.pad(sta, (0, L - len(sta)), constant_values=0.0)
                elif len(sta) > L:
                    sta = sta[:L]
                
                rows.append(pd.DataFrame({'usr': u, 'loc': loc, 'tim': tim, 'sta': sta}))
        if not rows:
            return pd.DataFrame(columns=['usr','loc','tim','sta'])
        D = pd.concat(rows, ignore_index=True).sort_values(['usr','tim']).reset_index(drop=True)

        print(-0.6,'data_prepare')
    
        # —— 2) 基站坐标（经纬度），对齐到 loc 索引
        map_json = os.path.join(self.PATH, f'uli_index_dict.json')
        with open(map_json, 'r') as f:
            uli2idx = json.load(f)               # {c_uli(str)->idx(int)}
        idx2uli = {int(v): k for k, v in uli2idx.items()}

        bs_pkl = os.path.join(f'./data_vae/handled_data/operator{op}', 'bs.pkl')
        with open(bs_pkl, 'rb') as f:
            obj = pickle.load(f)              # list[dict] 或 dict
        if isinstance(obj, list):
            df = pd.DataFrame(obj)
        elif isinstance(obj, dict):
            df = pd.DataFrame.from_dict(obj, orient='records')
        else:
            df = pd.DataFrame(obj)
        
        bs = df[['c_uli', 'c_lon', 'c_lat']].copy()
        bs['c_uli'] = bs['c_uli'].astype(str)
        bs['c_lon'] = pd.to_numeric(bs['c_lon'])
        bs['c_lat'] = pd.to_numeric(bs['c_lat'])
        bs_map = bs.set_index('c_uli')[['c_lon','c_lat']].to_dict('index')

        # 仅取实际用到的 loc 索引，构造按新连续索引的 GPS，并重映射 D['loc']
        used_idx = np.sort(D['loc'].unique())
        lon = []; lat = []
        for old in used_idx:
            uli = idx2uli.get(int(old))
            assert uli in bs_map, f'missing base station for loc idx {old}'
            lon.append(float(bs_map[uli]['c_lon']))
            lat.append(float(bs_map[uli]['c_lat']))
        gps_ll = np.stack([np.array(lon), np.array(lat)], axis=1)  # 列顺序: [lon, lat]
        old2new = {old:i for i, old in enumerate(used_idx)}
        D['loc'] = D['loc'].map(old2new).astype(int)

        print(-0.5,'data_prepare')
        
        # —— 3) LOCATION_MODE 处理（对齐 dfprepare_ISP）
        if self.LOCATION_MODE == '0':
            # 原始小区级
            self.GPS = gps_ll.astype(float)                 # (N,2) [lon,lat]
            self.POI = np.zeros((self.GPS.shape[0], 1), int) # 占位
            self.D   = D.copy()
        else:
            # 网格化（用经纬度度数与 DIVIDE_LEVEL）
            MIN_LAT, MIN_LON = float(np.min(lat)), float(np.min(lon))
            MAX_LAT, MAX_LON = float(np.max(lat)), float(np.max(lon))
    
            def location2Id(row):
                la = row['lat']; lo = row['lon']
                gx = int((la - MIN_LAT) // self.DIVIDE_LEVEL)
                gy = int((lo - MIN_LON) // self.DIVIDE_LEVEL)
                W  = 1 + int((MAX_LON - MIN_LON) // self.DIVIDE_LEVEL)
                return gx * W + gy
    
            # 给每条记录带上经纬度以便分箱
            D['lat'] = gps_ll[D['loc'].values, 1]
            D['lon'] = gps_ll[D['loc'].values, 0]
            D['grid_raw'] = D.apply(location2Id, axis=1)
    
            # 压缩为连续 loc 索引
            VALIDID = np.sort(D['grid_raw'].unique())
            grid2idx = {g:i for i, g in enumerate(VALIDID)}
            D['loc'] = D['grid_raw'].map(grid2idx).astype(int)
            D = D.drop(columns=['grid_raw'])
    
            # 生成网格中心点作为 GPS
            W = 1 + int((MAX_LON - MIN_LON) // self.DIVIDE_LEVEL)
            def id2center(gid):
                la_idx = gid // W
                lo_idx = gid %  W
                lat_c = la_idx * self.DIVIDE_LEVEL + MIN_LAT + 0.5 * self.DIVIDE_LEVEL
                lon_c = lo_idx * self.DIVIDE_LEVEL + MIN_LON + 0.5 * self.DIVIDE_LEVEL
                return (lon_c, lat_c)
            gps_grid = np.array([id2center(g) for g in VALIDID], dtype=float)  # [lon,lat]
    
            self.GPS = gps_grid
            self.POI = np.zeros((self.GPS.shape[0], 1), int)
            self.D   = D.copy()

            print(-0.4,'data_prepare')

        # —— 4) 返回与 ISP 一致的输出列
        return D[['usr','loc','tim','sta']]

##################################
##################################
##################################
    
    
    # Data Pre-process: Combine neighboring data points that have same location ID
    def preprocess_duplicate(self, data):
        d = pd.DataFrame.from_dict(data)
        dup_start = (d['loc'] != d['loc'].shift(1)) & (d['loc'] == d['loc'].shift(-1))
        dup_end = (d['loc'] == d['loc'].shift(1)) & (d['loc'] != d['loc'].shift(-1))
        dup = (dup_start * dup_start.cumsum()) + (dup_end * dup_end.cumsum()).to_numpy()
        if sum(dup) == 0:
            return data
        for x in range(1, max(dup) + 1):
            slice = np.where(dup == x)[0]
            dup[slice[0]: slice[1] + 1] = x
        d['dup'] = dup
        def duplicate(x):
            if (x['dup'] == 0).sum():
                return x
            a = x.iloc[0:1]
            a['sta'] = x['sta'].sum()
            return pd.DataFrame(a)
        m = d.groupby('dup').apply(duplicate)
        m = m.reset_index(drop = True).sort_values(by=['tim'])
        return {'loc': np.array(m['loc']), 'tim': np.array(m['tim']), 'sta': np.array(m['sta'])}

    # Data Pre-process: Find out the representative location ID for a bursty period
    def preprocess_aggregate(self, data):
        d = pd.DataFrame.from_dict(data)
        if d.shape[0] == 0:
            return 
        agg = (d['sta'] < self.TIME_MIN)
        agg_start = (agg != agg.shift(1)) & (agg == agg.shift(-1)) & agg
        agg_end = (agg == agg.shift(1)) & (agg != agg.shift(-1)) & agg
        agg = (agg_start * agg_start.cumsum()) + (agg_end * agg_end.cumsum()).to_numpy()
        for x in range(1, max(agg) + 1):
            slice = np.where(agg == x)[0]
            agg[slice[0]: slice[1] + 1] = x
        d['agg'] = agg
        def aggregate(x):
            if (x['agg'] == 0).sum():
                return x
            a = x.groupby('loc').sum()
            a = a.reset_index()
            b = a[a['sta'] == a['sta'].max()].iloc[0:1]
            b['tim'] = x['tim'].min()
            b['sta'] = x['sta'].sum()
            return b
        m = d.groupby('agg').apply(aggregate).reset_index(drop = True)
        m = m[m['sta'] >= self.TIME_MIN]
        if m.shape[0] == 0:
            return
        m = m.sort_values(by='tim')
        n = m['sta'].iloc[-1]
        m['sta'] = (m['tim'].shift(-1) - m['tim']).fillna(n)
        return {'loc': np.array(m['loc']), 'tim': np.array(m['tim']), 'sta': np.array(m['sta'])}

    # Data Pre-process: Split the data into trajectories
    def preprocess_sparse(self, data):
        d = pd.DataFrame.from_dict(data)
        d['day'] = d['tim'] // self.tim_size
        cut = {}
        def sparse(x):
            if x.shape[0] < self.MIN_LEN:
                return 
            tim = x['tim'].min()
            if x['sta'].iloc[-1] < self.infer_maxlast:
                cut[tim] = {'loc': np.array(x['loc']), 'tim': np.array(x['tim']), 'sta': np.array(x['sta'])}
            else:
                if x.shape[0] == self.MIN_LEN:
                    return
                cut[tim] = {'loc': np.array(x['loc'])[:-1], 'tim': np.array(x['tim'])[:-1], 'sta': np.array(x['sta'])[:-1]}
        _ = d.groupby('day').apply(sparse)
        return cut

    # Data Pre-process: Duplicate -> Aggrogate -> Duplicate -> Sparse
    def preprocess(self, D):
        D = D[D['sta'] != 0]

        # 按照用户来分组数据
        data1 = {}
        def divide(x):
            user = x['usr'].min()
            time = x['tim'].min()
            data1[user] = {time: {'loc': np.array(x['loc'])[:-1], 'tim': np.array(x['tim'])[:-1], 'sta': np.array(x['sta'])[:-1]}}
        _ = D.groupby('usr').apply(divide)

        data2 = {}
        data = {}
        for usr in data1:
            data2[usr] = {}
            data[usr] = {}
            for tim in data1[usr]:
                """
                去重合并 → preprocess_duplicate：把相邻同一 loc 的连续段并成一个点，tim 取该段首时刻，sta 改为该段时长之和。
                短停聚合 → preprocess_aggregate：把时长 < TIME_MIN 的连续“抖动段/爆发段”视作一簇，在簇内按累计时长选代表loc（停留最多的那个），代表点的
                    tim = 簇起始时间
                    sta = 簇总时长
                    聚合后按时间排序，并用相邻时刻差重算时长：sta[i] = tim[i+1] - tim[i]，最后一段保留原末段时长；仍 < TIME_MIN 的段被丢弃。
                再次去重：聚合后可能出现的新相邻同 loc 段，再合并一次。
                按天切分 → preprocess_sparse：以 day = tim // tim_size（默认 1440 分钟）分日；
                    丢弃长度 < MIN_LEN 的日轨；
                    若末段 sta ≥ infer_maxlast（默认 1440）会截掉末尾，避免跨天污染；
                    生成“每用户的多条日内轨迹”。
                """
                # data2[usr][tim] = self.preprocess_duplicate(data1[usr][tim])
                # data2[usr][tim] = self.preprocess_aggregate(data2[usr][tim])
                # if data2[usr][tim] == None:
                #     continue
                # data2[usr][tim] = self.preprocess_duplicate(data2[usr][tim])
                # data[usr].update(self.preprocess_sparse(data2[usr][tim]))

                data[usr].update(self.preprocess_sparse(data1[usr][tim]))
        for usr in data:
            data[usr] = {idx: x for idx, x in enumerate(list(data[usr].values()))} 
        return data

    @staticmethod
    def _key_to_int_like(x):
        s = str(x)
        return int(s) if s.isdigit() else s  # 非纯数字保持原样用于稳定排序
    
    def attrprepare(self):
        # 统一 DATA 的键为 str
        if not all(isinstance(k, str) for k in self.DATA.keys()):
            self.DATA = {str(k): v for k, v in self.DATA.items()}

        self.USERLIST = [u for u in self.DATA.keys() if len(self.DATA[u]) > 0]  # list[str]
        
        # 建 uid<->int 双向映射（int 从 0 开始）
        self.uid2int = {u: i for i, u in enumerate(self.USERLIST)}
        self.int2uid = {i: u for u, i in self.uid2int.items()}


        # —— 用户列表（非空用户）
        
        self.uid2int  = {u: i for i, u in enumerate(self.USERLIST)}

        print(len(self.USERLIST),'len(self.USERLIST)')
    
        # —— 首次构建时做 ID 过滤与重映射，并落盘
        if not self.EXIST:
            # 1) 收集实际出现的 loc id
            used = []
            for usr in self.USERLIST:
                for k in self.DATA[usr]:
                    used.append(self.DATA[usr][k]['loc'])
            self.FILTEREDID = np.unique(np.concatenate(used).astype(int)) if len(used) else np.array([], dtype=int)
    
            # 2) 过滤 GPS / POI 到使用到的 loc 子集
            self.GPS = self.GPS[np.ix_(self.FILTEREDID)]
            if self.NAME not in ['operator0', 'operator1', 'operator3', 'GeoLife'] and self.POI is not None:
                self.POI = self.POI[np.ix_(self.FILTEREDID)]
    
            # 3) 将每条样本里的 loc 重映射到 [0, len(FILTEREDID)) 连续索引
            #    old_id -> new_id 的查找用 np.searchsorted
            def remap_loc(arr):
                pos = np.searchsorted(self.FILTEREDID, arr)
                # 安全性：若存在未找到（越界或值不同），抛错
                bad = (pos < 0) | (pos >= len(self.FILTEREDID)) | (self.FILTEREDID[pos] != arr)
                if np.any(bad):
                    raise ValueError(f"loc 中存在未出现在 FILTEREDID 的值: {arr[bad][:8]}")
                return pos.astype(int)
    
            for usr in self.USERLIST:
                for k in self.DATA[usr]:
                    self.DATA[usr][k]['loc'] = remap_loc(self.DATA[usr][k]['loc'].astype(int))
    
            # 4) 仅保留非空用户的数据引用并保存
            self.DATA = {usr: self.DATA[usr] for usr in self.USERLIST}
            np.save(self.PATH + f'DATA_{self.LOCATION_MODE}.npy', self.DATA)
            np.save(self.PATH + f'GPS_{self.LOCATION_MODE}.npy',  self.GPS)
            if self.NAME != 'GeoLife' and self.POI is not None:
                np.save(self.PATH + f'POI_{self.LOCATION_MODE}.npy',  self.POI)
    
        # —— 构建全局样本索引映射：每条样本 = (uid, day_key)
        self.index_map = []
        per_user_counts = []
        for uid in self.USERLIST:
            day_keys = sorted(self.DATA[uid].keys(), key=lambda x: int(str(x)) if str(x).isdigit() else str(x))
            per_user_counts.append(len(day_keys))
            for k in day_keys:
                self.index_map.append((uid, k))
    
        # —— 统计量（兼容旧代码：提供 LENS / IDX，但 __getitem__ 建议用 index_map）
        self.LENS = np.array(per_user_counts, dtype=np.int64) if len(per_user_counts) else np.zeros(0, dtype=np.int64)
        self.IDX  = np.cumsum(self.LENS) if len(self.LENS) else np.zeros(0, dtype=np.int64)
    
        # —— 维度信息
        self.loc_size = int(self.GPS.shape[0])
        if self.NAME in ['operator0', 'operator1', 'operator3', 'GeoLife'] or self.POI is None:
            self.poi_size = 0
        else:
            self.poi_size = int(self.POI.shape[1])
        self.usr_size = len(self.USERLIST)


    # Load the data from existing files
    def loaddata(self):
        if os.path.exists(self.PATH + 'DATA_' + self.LOCATION_MODE + '_train.npy'):
            #                                                  这两个地方没有_train
            data_raw = np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_train.npy', allow_pickle=True).item()
            data1 = {}
            for i,j in data_raw.items():
                data1[i] = j
            self.DATA = data1
            for i, j in np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_test.npy', allow_pickle=True).item().items():
                self.DATA[i] = j
            for i, j in np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_val.npy', allow_pickle=True).item().items():
                self.DATA[i] = j
            # self.DATA = self.DATA.update(np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_test.npy', allow_pickle=True).item())
            # self.DATA = self.DATA.update(np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_val.npy', allow_pickle=True).item())
            self.GPS = np.load(self.PATH + 'GPS_' + self.LOCATION_MODE + '.npy', allow_pickle=True)
            if self.NAME == 'GeoLife' or self.NAME in ['operator0','operator1','operator3']:
                self.POI = None
            else:
                self.POI = np.load(self.PATH + 'POI_' + self.LOCATION_MODE + '.npy', allow_pickle=True)
            return True
        return False

    # getitem using self.IDX
    # def __getitem__(self, index):
        # print(index,'111123123')
        # user = np.where(self.IDX > index)[0][0]
        # traj = index - self.IDX[user - 1]  if user > 0 else index 
        # userID = self.USERLIST[user]
        # output = self.DATA[userID][traj]
        # output['usr'] = userID * np.ones(output['sta'].shape[0], dtype=int)
        # return output
    def __len__(self):
        # 全局样本数
        return len(self.index_map)

    def __getitem__(self, idx):
        # 只接受整型/np整数。若是字符串/tuple，先归一化到整型索引
        import numpy as _np
        if isinstance(idx, (str, tuple, dict)):
            raise TypeError("Dataset 仅支持整型索引。请使用 split() 返回的整型索引或默认 Sampler。")
        if isinstance(idx, _np.generic):
            idx = int(idx)
    
        uid, day_key = self.index_map[idx]
        sample = self.DATA[uid][day_key]   # {'loc','tim','sta'}
    
        # 复制一份避免原地修改
        out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sample.items()}
        uid_int = self.uid2int[uid]
        T = len(out.get('sta', []))
        out['usr'] = np.full(T, uid_int, dtype=int)  # 数值用户ID
        return out

    def split(self, testprop=0.1, validprop=0):
        # 读取你已有的划分文件（用户级别的ID集合）
        train_users = list(np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_train.npy', allow_pickle=True).item().keys())
        test_users  = list(np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_test.npy',  allow_pickle=True).item().keys())
        valid_users = list(np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_val.npy',   allow_pickle=True).item().keys())

        print(len(train_users),len(test_users),len(valid_users),'split train_users data_prepare')
    
        train_set, valid_set, test_set = set(train_users), set(valid_users), set(test_users)
    
        # 将用户级集合映射到“样本级整型索引”
        train_idx, valid_idx, test_idx = [], [], []
        for i, (uid, _) in enumerate(self.index_map):
            if uid in train_set:
                train_idx.append(i)
            elif uid in valid_set:
                valid_idx.append(i)
            elif uid in test_set:
                test_idx.append(i)

        print(len(train_idx),len(valid_idx),len(test_idx),'split train_idx data_prepare')

        
        return train_idx, valid_idx, test_idx
        
    # def split(self, testprop = 0.1, validprop = 0):
    #     train1 = np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_train.npy', allow_pickle=True)
    #     trainid = list(train1.item().keys())
    #     test1 = np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_test.npy', allow_pickle=True)
    #     testid = list(test1.item().keys())
    #     val1 = np.load(self.PATH + 'DATA_' + self.LOCATION_MODE + '_val.npy', allow_pickle=True)
    #     validid = list(val1.item().keys())

    #     # with open(self.PATH + 'DATA_' + self.LOCATION_MODE + '_train.pkl', 'rb') as f:
    #     #     train_data = pickle.load(f)          # 期望是 dict-like: {uid: ...}
    #     # trainid = list(train_data.keys())
    #     # with open(self.PATH + 'DATA_' + self.LOCATION_MODE + '_test.pkl', 'rb') as f:
    #     #     test_data = pickle.load(f)          # 期望是 dict-like: {uid: ...}
    #     # testid = list(train_data.keys())
    #     # with open(self.PATH + 'DATA_' + self.LOCATION_MODE + '_val.pkl', 'rb') as f:
    #     #     valid_data = pickle.load(f)          # 期望是 dict-like: {uid: ...}
    #     # validid = list(train_data.keys())
        

    #     # print(testid)
        
    #     return trainid, validid, testid


# Get minibatches
def mycollatefunc(batch):
    output = {'lengths' : [data['loc'].shape[0] for data in batch]}
    for feature in batch[0]:
        output[feature] = []
        for data in batch:
            output[feature].append(torch.tensor(data[feature]))
        pad_val = -1 if feature in ['usr', 'loc'] else 0
        output[feature] = pad_sequence(output[feature], batch_first=True, padding_value=pad_val)
    return output

"""
def reform(mydata_class, subset, name):
    data_out = {}
    for i in range(len(subset)):
        traj = subset[i]  # 让 Subset 负责把 i -> 全局int索引 -> dataset.__getitem__
        
            {'loc': array([  54, 4445, 6419, 1101,  382,  752, 4295, 5538, 5824,  499, 3156,
            662, 1460, 1568, 4389, 1100, 1877, 1101, 2785, 4241, 3835, 4445],
          dtype=int32), 'tim': array([ 594.95,  869.95,  870.58,  872.93,  874.28,  874.97,  877.85,
            881.97,  883.27,  925.18, 1228.1 , 1231.67, 1232.13, 1232.85,
           1233.85, 1234.37, 1237.5 , 1239.95, 1240.38, 1242.1 , 1244.63,
           1245.65], dtype=float32), 'sta': array([275.  ,   0.63,   2.35,   1.35,   0.69,   2.88,   4.12,   1.3 ,
            41.91, 302.92,   3.57,   0.46,   0.72,   1.  ,   0.52,   3.13,
             2.45,   0.43,   1.72,   2.53,   1.02], dtype=float32), 'usr': array([2217, 2217, 2217, 2217, 2217, 2217, 2217, 2217, 2217, 2217, 2217,
           2217, 2217, 2217, 2217, 2217, 2217, 2217, 2217, 2217, 2217])} 10001 reform
        
        user = int(traj['usr'][0]) if len(traj['usr']) else -1
        d = data_out.setdefault(user, {})
        k = len(d)
        d[k] = {'loc': traj['loc'], 'tim': traj['tim'], 'sta': traj['sta']}
    subset.dataset.REFORM[name] = data_out
"""
def reform(mydata_class, subset, name):
    """
    把 Subset 按“用户字符串ID -> 天序号 -> 轨迹”重组到 dataset.REFORM[name]
    依赖：subset.dataset.int2uid 已建立，形如 {int_id: "UID_HEX"...}
    """
    ds = subset.dataset
    int2uid = mydata_class.int2uid  # {int->str}

    data_out = {}
    for i in range(len(subset)):
        traj = subset[i]  # {'loc','tim','sta','usr'(整型ID序列)}
        usr_arr = traj.get('usr')
        if usr_arr is None or len(usr_arr) == 0:
            continue
        int_id = int(usr_arr[0])
        uid = int2uid.get(int_id)
        if uid is None:
            # 未映射到字符串ID，兜底为字符串化的整型
            uid = str(int_id)

        d = data_out.setdefault(uid, {})      # 关键：用“字符串用户ID”做键
        k = len(d)                             # 简单递增 day_key
        d[k] = {
            'loc': traj['loc'],
            'tim': traj['tim'],
            'sta': traj['sta'],
        }

    ds.REFORM[name] = data_out
