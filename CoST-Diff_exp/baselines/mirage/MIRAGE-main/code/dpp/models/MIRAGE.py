import dpp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from dpp.data.batch import Batch
from dpp.utils import diff

class VAE(nn.Module):
    def __init__(self,input_dim, hidden_dim, latent_dim,vae_mse_lambda):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.fc1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc21 = nn.Linear(hidden_dim, latent_dim)
        self.fc22 = nn.Linear(hidden_dim, latent_dim)
        self.fc4 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )
        self.mseloss = nn.MSELoss(reduction = 'mean')
        self.vae_mse_lambda = vae_mse_lambda
    def encode(self, x):
        h1 = self.fc1(x)
        return self.fc21(h1), self.fc22(h1)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self, z):
        return self.fc4(z)

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, self.input_dim))
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decode(z)
        return self.loss(reconstructed, x, mu, logvar)

    def loss(self,recon_x, x, mu, logvar):

        MSE = self.mseloss(recon_x, x.view(-1, self.input_dim))
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return MSE/self.vae_mse_lambda,KLD


class MIRAGE(nn.Module):
    def __init__(
        self,
        num_marks: int,
        sequence_count : int,
        num_locations : int,
        mean_log_inter_time: float = 0.0,
        std_log_inter_time: float = 1.0,
        tpp_sequence_embedding_size: int = 32,
        context_size: int = 32,
        tpp_mark_embedding_size: int = 32,
        time_interval_embedding_size: int = 32,
        tpp_loc_embedding_size: int = 32,
        tpp_time_embedding_size: int = 16,
        vae_hidden: int = 32,
        vae_latent: int = 2,
        vae_mse_lambda: int = 1,
        poi_category: dict = {},
        poi_gps_dict: dict = {},
        tpp_sequential_type: str = "GRU",

    ):
        super().__init__()
        self.num_marks=num_marks
        self.sequence_count=sequence_count
        self.num_locations=num_locations
        self.mean_log_inter_time=mean_log_inter_time
        self.std_log_inter_time=std_log_inter_time
        self.tpp_sequence_embedding_size=tpp_sequence_embedding_size
        self.context_size=context_size
        self.tpp_mark_embedding_size=tpp_mark_embedding_size
        self.time_interval_embedding_size=time_interval_embedding_size
        self.tpp_loc_embedding_size=tpp_loc_embedding_size
        self.tpp_time_embedding_size=tpp_time_embedding_size
        self.vae_hidden=vae_hidden
        self.vae_latent=vae_latent
        self.vae_mse_lambda=vae_mse_lambda
        self.poi_category=poi_category
        self.poi_gps_dict=poi_gps_dict
        self.tpp_sequential_type=tpp_sequential_type

        self.sequence_encoder = nn.Embedding(self.sequence_count,self.tpp_sequence_embedding_size) # 用户 / 序列 embedding（VAE 用）
        self.loc_embedding = nn.Embedding(self.num_locations, self.tpp_loc_embedding_size, padding_idx = 0)# POI embedding
        self.delta_t_hour_emb = nn.Embedding(169,self.time_interval_embedding_size) # Δt embedding（用于 revisit）
        self.num_features = 1 + self.tpp_mark_embedding_size + self.tpp_loc_embedding_size
        self.mark_embedding = nn.Embedding(self.num_marks, self.tpp_mark_embedding_size, padding_idx = 0) # mark embedding
        self.mark_linear = nn.Linear(self.context_size+self.tpp_time_embedding_size+self.tpp_sequence_embedding_size, self.num_marks)
        self.time_embedding = nn.Embedding(169, self.tpp_time_embedding_size) # 小时 embedding（0–168）
        self.context_init = nn.Parameter(torch.zeros(self.context_size))  # initial state of the RNN
        self.transform = nn.Linear(self.num_features, self.context_size)
        self.sequential = getattr(nn, self.tpp_sequential_type)(input_size=self.context_size, hidden_size=self.context_size, batch_first=True)
        self.revisit_explore_linear = nn.Sequential(
                nn.Linear(self.context_size + self.tpp_time_embedding_size+self.tpp_sequence_embedding_size+self.tpp_mark_embedding_size, 8*self.context_size),
                nn.ReLU(),
                nn.Linear(8*self.context_size, 2*self.context_size),
                nn.ReLU(),
                nn.Linear(2*self.context_size, 2),
        )
        self.delta_t_mlp_hour = nn.Sequential(nn.Linear(self.time_interval_embedding_size, 2*self.time_interval_embedding_size),
            nn.ReLU(),
            nn.Linear(2*self.time_interval_embedding_size, self.time_interval_embedding_size),
            nn.ReLU(),
            nn.Linear(self.time_interval_embedding_size, 1),
            )
        
        self.poi_linear = nn.Linear(self.context_size + self.tpp_time_embedding_size + self.tpp_sequence_embedding_size + self.tpp_mark_embedding_size, self.num_locations)
        self.user_vae = VAE(self.tpp_sequence_embedding_size, self.vae_hidden, self.vae_latent, self.vae_mse_lambda)

    def get_features(self, batch: dpp.data.batch) -> torch.Tensor:
        features = torch.log(batch.inter_times + 1e-8).unsqueeze(-1)  
        features = (features - self.mean_log_inter_time) / self.std_log_inter_time
        poi_emb = self.loc_embedding(batch.checkins)
        mark_emb = self.mark_embedding(batch.marks)  
        features = torch.cat([features, mark_emb], dim=-1)
            
        features = torch.cat([features,poi_emb], dim=-1)
        return features  

    def get_context(self, features: torch.Tensor, batch: dpp.data.batch, remove_last: bool = True) -> torch.Tensor:
        """
        Get the context (history) embedding from the sequence of events.

        Args:
            features: Feature vector corresponding to each event,
                shape (batch_size, seq_len, num_features)
            remove_last: Whether to remove the context embedding for the last event.

        Returns:
            context: Context vector used to condition the distribution of each event,
                shape (batch_size, seq_len, context_size) if remove_last == Ture
                shape (batch_size, seq_len + 1, context_size) if remove_last == False

        """
        features = self.transform(features.float())
        context = self.sequential(features)[0]        

        context_init = self.context_init[None, None, :].expand(context.shape[0], 1, -1)
        # Shift the context by vectors by 1: context embedding after event i is used to predict event i + 1
        if remove_last:
            context = context[:, :-1, :]
        context = torch.cat([context_init, context], dim=1)
        # (batch, seq_len, context_size)
        return context

    def get_inter_time_dist(self, context: torch.Tensor) -> torch.distributions.Distribution:
        """
        Get the distribution over inter-event times given the context.

        Args:
            context: Context vector used to condition the distribution of each event,
                shape (batch_size, seq_len, context_size)

        Returns:
            dist: Distribution over inter-event times, has batch_shape (batch_size, seq_len)

        """
        raise NotImplementedError()

    def get_delta_t_untill_next(self, arrival_times):
        arrival_time_prev = arrival_times[:,:-1]
        arrival_time_cur = arrival_times[:,1:]
        len_s = arrival_time_prev.shape[1]
        arrival_time_prev = arrival_time_prev.unsqueeze(1).repeat(1,len_s,1)
        arrival_time_cur = arrival_time_cur.unsqueeze(2)
        delta_t = (arrival_time_cur - arrival_time_prev).double()
        delta_t = torch.where(delta_t < 0.0, 0.0, delta_t)
        return delta_t

    def get_poi_init_score(self, context_init:torch.Tensor, sample: bool = False) -> torch.Tensor:
        init_score = self.poi_linear(context_init)
        if sample:
            init_score = init_score[:,:,1:]
        init_score = torch.softmax(init_score,dim=-1)
        return init_score


    def revisit_mechanism(self, context: torch.Tensor, poi: torch.Tensor, arrival_times: torch.Tensor, sample: bool = False) -> torch.Tensor:
        batch_size, seq_len = context.shape[0], context.shape[1]
        delta_t = self.get_delta_t_untill_next(arrival_times)*24
        poi_matrix= poi.unsqueeze(2).repeat(1,1,delta_t.shape[2]).transpose(-1,-2)
        delta_t_mask = delta_t.bool().float()
        poi_prev = (poi_matrix * delta_t_mask).float()

        delta_t = delta_t.long()
        delta_t = torch.where(delta_t > 168, 168, delta_t)
        delta_t = self.delta_t_hour_emb(delta_t)
        delta_t = self.delta_t_mlp_hour(delta_t).squeeze(3)

        #revisit score
        delta_t.masked_fill_(~(delta_t_mask.bool()), float('-inf'))
        delta_t_weights = F.softmax(delta_t, dim=-1)

        revisit_score = torch.zeros(batch_size, seq_len, self.num_locations, device=context.device)
        revisit_score.scatter_add_(2, poi_prev.long(), delta_t_weights)
        revisit_score_masked = (revisit_score == 0)
        aggregated_revisit_score = revisit_score

        if sample:
            aggregated_revisit_score = aggregated_revisit_score[:,:,1:]
        #explore score mask
        explore_score_masked = ~revisit_score_masked
        return aggregated_revisit_score, explore_score_masked


    def explore_mechanism(self, context: torch.Tensor, explore_score_masked: bool, sample: bool = False) -> torch.Tensor:
        explore_score = self.poi_linear(context)
        explore_score.masked_fill_(explore_score_masked, float('-inf'))
        if sample:
            explore_score = explore_score[:,:,1:]
        return torch.softmax(explore_score,dim=-1)

    def get_poi_prob(self, context: torch.Tensor, batch: dpp.data.batch, sample: bool = False)-> torch.Tensor:
        
        poi = batch.checkins
        arrival_times = batch.inter_times.cumsum(-1)
        revisits = batch.revisit
        if not sample:
            poi = poi[:,:-1]
        poi_init_score = self.get_poi_init_score(context[:,[0],:],sample)

        revisit_out = self.revisit_explore_linear(context[:,1:,:]).squeeze()
        revisit_out = torch.softmax(revisit_out,dim=-1)

        revisit_score, explore_score_masked = self.revisit_mechanism(context[:,1:,:], poi, arrival_times, sample)
        explore_score = self.explore_mechanism(context[:,1:,:], explore_score_masked, sample)
        if sample:
            revisit_dist = Categorical(probs=revisit_out)
            revisit_prob = revisit_dist.sample()
            revisit_prob = revisit_prob.unsqueeze(-1)
        else:
            revisit_prob = revisits[:,1:].unsqueeze(2)
        poi_final_score = revisit_score * revisit_prob + (1-revisit_prob)*explore_score
        poi_final_score = torch.concat([poi_init_score, poi_final_score],dim=1)
        return poi_final_score,revisit_out

    def log_prob(self, batch: dpp.data.batch) -> torch.Tensor:
        """
        计算整个 batch 的负对数似然 (NLL)，包含时间、mark、POI 以及 revisit 机制
    
        Args:
            batch: dpp.data.batch 对象，包含 inter_times, marks, checkins, mask 等信息
    
        Returns:
            torch.Tensor: batch 的负对数似然（可以直接作为 loss 使用）
        """
    
        # ===== 1. 特征和上下文编码 =====
        features = self.get_features(batch)        # [B, T, F] 包含 Δt, mark embedding, POI embedding
        context = self.get_context(features, batch) # [B, T, context_size] RNN/GRU 编码历史上下文
    
        # 处理用户序列索引
        if isinstance(batch.seq_idx, list):
            seqs = torch.cat(batch.seq_idx)
        else:
            seqs = batch.seq_idx 
    
        # 计算小时索引（0~168，7天 x 24小时）
        zero_hour = torch.zeros(1).expand(context.shape[0], -1).long()          # 用于初始时间步
        hour = (batch.inter_times.cumsum(-1) * 24).long()                       # Δt 累积得到到达时间（小时）
        hour_next = torch.where(hour > 168, 168, hour)                           # 超过 168 小时就截断
        hour_current = torch.cat([zero_hour, hour_next], dim=-1)                 # 当前时间步 embedding 用
    
        # 小时 embedding
        hour_emb_current = self.time_embedding(hour_current)[:, :-1, :]          # 当前事件的时间 embedding
        hour_emb_next = self.time_embedding(hour_next)                            # 下一个事件的时间 embedding
    
        # 用户序列 embedding
        seq_emb = self.sequence_encoder(seqs).unsqueeze(1).repeat(1, features.shape[1], 1)
    
        # 拼接上下文 + 用户 embedding + 当前小时 embedding
        context_for_intertimes = torch.cat([context, seq_emb, hour_emb_current], dim=-1)
    
        # ===== 2. 时间间隔 Δt 的负对数似然 =====
        inter_time_dist = self.get_inter_time_dist(context_for_intertimes)  # 得到 LogNormalMixtureDistribution
        inter_times = batch.inter_times.clamp(1e-10)                        # 防止 log(0)
        log_p_time = inter_time_dist.log_prob(inter_times)                  # 每个时间间隔的 log probability
    
        # ===== 3. 处理最后一个事件的生存函数 =====
        last_event_idx = batch.mask.sum(-1, keepdim=True).long()             # 每条轨迹最后事件的索引
        log_surv_all = inter_time_dist.log_survival_function(inter_times)   # log survival function
        log_surv_last = torch.gather(log_surv_all, dim=-1, index=last_event_idx).squeeze(-1)
        # log_surv_last 是最后一个事件的“未发生概率”，用于 NLL 修正
    
        # ===== 4. Mark 类别的负对数似然 =====
        context_for_category = torch.concat([context, seq_emb, hour_emb_next], dim=-1)
        mark_logits = torch.log_softmax(self.mark_linear(context_for_category), dim=-1)
        mark_dist = Categorical(logits=mark_logits)
        log_p_time += mark_dist.log_prob(batch.marks)  # 累加时间 log_prob
    
        # 根据 mask 只保留有效事件
        log_p_time *= batch.mask
        # 时间总 log likelihood
        time_ll = log_p_time.sum(-1) + log_surv_last
    
        # ===== 5. POI / revisit 部分 =====
        next_mark_emb = self.mark_embedding(batch.marks)
        context_for_poi = torch.cat([context_for_category, next_mark_emb], dim=-1)
    
        poi_prob, revisit_prob = self.get_poi_prob(context_for_poi, batch)  # 得到 POI 分布和 revisit 概率
        pois_dist = Categorical(probs=poi_prob)
        revisit_dist = Categorical(probs=revisit_prob)
    
        # POI 的 log probability
        log_p_poi = pois_dist.log_prob(batch.checkins)
        log_p_poi *= batch.mask  # mask 无效事件
        # Revisit 的 log probability
        log_p_revisit = revisit_dist.log_prob(batch.revisit.float()[:,1:])
        log_p_revisit *= batch.mask[:,1:]  # mask 对应偏移 1
    
        # POI 总 log likelihood
        poi_ll = log_p_poi.sum(-1) + log_p_revisit.sum(-1)
    
        # ===== 6. 返回负对数似然 =====
        return -time_ll - poi_ll


    def sample(self, t_end: float, batch_size: int = 1) -> Batch:  
        z = torch.randn(batch_size,self.vae_latent)
        tpp_seq_emb = self.user_vae.decode(z).view(batch_size,1,-1)

        tpp_context_init = self.context_init[None, None, :].expand(batch_size, 1, -1)
        tpp_next_context = tpp_context_init

        zero_hour = torch.zeros(1).expand(batch_size, -1).long()
        hour_current = zero_hour       
        tpp_hours_emb_current =  self.time_embedding(hour_current)
        
        inter_times = torch.empty(batch_size, 0)
        pois = torch.empty(batch_size, 0)
        gps = torch.empty(batch_size, 0)
        marks = torch.empty(batch_size, 0, dtype=torch.long)
        
        generated = False
        while not generated:
            # ========= 1. 生成下一个事件的时间间隔 Δt =========
            # 将当前上下文 + 用户级VAE嵌入 + 当前时间段嵌入拼接
            tpp_next_context_for_delta_t = torch.cat(
                [tpp_next_context, tpp_seq_emb, tpp_hours_emb_current], dim=-1
            )[:, -1, :]  # 只取最后一个时间步作为条件
        
            # 根据上下文得到 inter-time 的分布
            inter_time_dist = self.get_inter_time_dist(tpp_next_context_for_delta_t)
        
            # 从分布中采样下一个时间间隔
            next_inter_times = inter_time_dist.sample()
        
            # 防止出现过小/为0的时间间隔
            next_inter_times = next_inter_times.clamp_min_(1.2e-4)
        
            # 将新生成的 inter-time 拼接到序列中
            inter_times = torch.cat(
                [inter_times, next_inter_times.unsqueeze(1)], dim=1
            )
        
            # ========= 2. 根据累计时间确定当前“小时段” =========
            # 将 inter-time 累加得到到达时间，并映射到 [0,168] 小时 7天
            hour = (inter_times.cumsum(-1) * 24).long()
            hour = torch.where(hour > 168, 168, hour)
        
            # 对时间段进行 embedding
            tpp_hours_emb = self.time_embedding(hour)
        
            # 取最新一步的时间 embedding
            tpp_hours_emb_next = tpp_hours_emb[:, [-1], :]




































            
        
            # ========= 3. 生成事件 mark（如行为/类别） =========
            # 用上下文 + 用户嵌入 + 时间嵌入预测 mark
            tpp_next_context_for_mark = torch.cat(
                [tpp_next_context, tpp_seq_emb, tpp_hours_emb_next], dim=-1
            )
        
            # 通过线性层得到 mark 的 logits，并去掉 padding 类（index 0）
            mark_logits = torch.log_softmax(
                self.mark_linear(tpp_next_context_for_mark)[:, :, 1:], dim=-1
            )[:, [-1], :]
        
            # 构造 mark 的分类分布
            mark_dist = Categorical(logits=mark_logits)
        
            # 采样下一个 mark，并加 1 恢复真实类别索引
            next_marks = mark_dist.sample() + 1
        
            # 将 mark 拼接进 mark 序列
            marks = torch.cat([marks, next_marks], dim=1)
        
            # ========= 4. 根据当前状态生成 POI =========
            if pois.shape[1] == 0:
                # 如果是第一个 POI，使用初始化打分函数
                next_mark_emb = self.mark_embedding(next_marks)
        
                tpp_next_context_for_poi = torch.cat(
                    [tpp_next_context_for_mark, next_mark_emb], dim=-1
                )
        
                # 得到第一个 POI 的概率分布
                poi_prob_next = self.get_poi_init_score(
                    tpp_next_context_for_poi, True
                )[:, -1, :]
            else:
                # 非第一个 POI：基于历史轨迹进行条件预测
                mark_emb = self.mark_embedding(marks)
        
                # 将用户级 embedding 扩展到时间维
                seq_emb = tpp_seq_emb.repeat(1, context.shape[1], 1)
        
                # 拼接上下文、用户、时间、mark 信息
                context_for_poi = torch.cat(
                    [context, seq_emb, tpp_hours_emb, mark_emb], dim=-1
                )
        
                # 构造 batch，用于 POI 概率预测
                one_batch = Batch(
                    inter_times=inter_times,
                    checkins=pois.long(),
                    day_hour=None,
                    seq_idx=None,
                    mask=torch.ones_like(inter_times),
                    marks=marks,
                )
        
                # 获取每一步的 POI 分布
                poi_prob, _ = self.get_poi_prob(
                    context_for_poi, one_batch, sample=True
                )
        
                # 取最后一步作为下一个 POI 的分布
                poi_prob_next = poi_prob[:, -1, :]
        
            # 根据 POI 概率构造分类分布
            poi_dist = Categorical(probs=poi_prob_next)
        
            # 采样下一个 POI（加 1 对齐真实 POI id）
            next_pois = poi_dist.sample() + 1
        
            # ========= 5. POI → GPS 映射 =========
            next_gps = []
            for idx in range(len(next_pois)):
                gps_str = self.poi_gps_dict[next_pois[idx].item()].split(',')
                next_gps.append(
                    torch.tensor([float(gps_str[0]), float(gps_str[1])])
                )
        
            next_gps = torch.stack(next_gps).unsqueeze(1)
        
            # 拼接 GPS 序列
            if gps.shape[1] == 0:
                gps = next_gps
            else:
                gps = torch.cat([gps, next_gps], dim=1)
        
            # 拼接 POI 序列
            pois = torch.cat([pois, next_pois.unsqueeze(1)], dim=1)
        
            # ========= 6. 用 POI 反推最终 mark（覆盖原预测） =========
            # 根据 POI 所属类别重新设置 mark
            next_marks = torch.zeros(batch_size, 1, dtype=torch.long)
            for i in range(batch_size):
                next_marks[i] = self.poi_category[next_pois[i].item()]
        
            # 将最后一个 mark 替换为 POI 对应的类别
            marks[:, [-1]] = next_marks
        
            # ========= 7. 判断是否终止生成 =========
            with torch.no_grad():
                # 所有 batch 中最小的累计时间是否超过 t_end
                generated = inter_times.sum(-1).min() > t_end
        
            # ========= 8. 更新上下文状态，用于下一步生成 =========
            one_batch = Batch(
                inter_times=inter_times,
                checkins=pois.long(),
                day_hour=None,
                seq_idx=None,
                mask=torch.ones_like(inter_times),
                marks=marks,
            )
        
            # 提取特征
            features = self.get_features(one_batch)
        
            # 更新上下文（保留最后一步）
            context = self.get_context(
                features, one_batch, remove_last=False
            )
        
            # 取最新一步作为下一轮的上下文
            tpp_next_context = context[:, [-1], :]
        
            # 更新时间 embedding
            tpp_hours_emb_current = tpp_hours_emb_next
