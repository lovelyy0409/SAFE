import torch
import torch.nn as nn
import numpy as np

import torch.nn.functional as F
import argparse


class ConditionalLinear(nn.Module):
    def __init__(self, num_in, num_out, n_steps):
        super(ConditionalLinear, self).__init__()
        self.num_out = num_out
        self.lin = nn.Linear(num_in, num_out)
        self.embed = nn.Embedding(n_steps, num_out)
        self.embed.weight.data.uniform_()

    def forward(self, x, t):
        t=t.long()
        out = self.lin(x)
        gamma = self.embed(t)
        # out = gamma.view(-1, self.num_out) * out

        out = gamma.view(t.size()[0], -1, self.num_out) * out
        return out


class MLP(nn.Module):
    def __init__(self, timesteps, dim,feature_size, seq_len ):
        super().__init__()
        n_steps = timesteps + 1
        # data_dim = seq_len*2
        data_dim = feature_size*2
        self.lin0 = nn.Linear(dim, feature_size)
        self.lin1 = ConditionalLinear(data_dim, 128, n_steps)
        self.lin2 = ConditionalLinear(128, 128, n_steps)
        self.lin3 = ConditionalLinear(128, 128, n_steps)
        self.feature_size = feature_size
        self.lin4 = nn.Linear(128,feature_size )
        # self.lin4 = nn.Linear(128,seq_len )
        self.lin_patch = nn.Linear(384,seq_len )
        self.dim = dim


    def forward(self, y_t ,t,enc_out):
        #enc_out_tile:[100*batch, nvar, patch_num, d_model_c
        
        #对L维度的MLP
        # y_t = y_t.permute(0,2,1) #[b,c,l]

        # enc_out =  self.lin0(enc_out).permute(0,2,1)  #[b,c,l] 
        # #对C维度的MLP
        y_t = y_t #[b,l,c]
        if enc_out.shape[-1] == self.dim:
            enc_out =  self.lin0(enc_out)  #[b,l,c] 
        else:
            enc_out = y_t

        #normal
        #enc_out =  self.lin0(enc_out)  #[b,l,c] 
        eps_pred = torch.cat((y_t, enc_out), dim=-1)  #[b,c,2l] or [b,l,2c]

        eps_pred = F.relu(self.lin1(eps_pred, t)) #[b,c,2l] to [b,c,128]
        residual = eps_pred
        eps_pred = F.relu(self.lin2(eps_pred, t)) + residual
        residual = eps_pred
        eps_pred = F.relu(self.lin3(eps_pred, t)) + residual
        eps_pred = self.lin4(eps_pred) #[b,c,128] to [b,c,l]
        # eps_pred = eps_pred.permute(0,2,1) #satisfy the [b,l,c] output setting
        return eps_pred

#ablation
# class MLP(nn.Module):
#     def __init__(self, timesteps, dim,feature_size, seq_len ):
#         super().__init__()
#         n_steps = timesteps + 1
#         # data_dim = seq_len*2
#         #ablation
#         # data_dim = feature_size*2
#         data_dim = feature_size
#         self.lin0 = nn.Linear(dim, feature_size)
#         self.lin1 = ConditionalLinear(data_dim, 128, n_steps)
#         self.lin2 = ConditionalLinear(128, 128, n_steps)
#         self.lin3 = ConditionalLinear(128, 128, n_steps)
#         self.feature_size = feature_size
#         self.lin4 = nn.Linear(128,feature_size )
#         # self.lin4 = nn.Linear(128,seq_len )
#         self.lin_patch = nn.Linear(384,seq_len )
#         self.dim = dim


#     def forward(self, y_t ,t,enc_out):
#         #enc_out_tile:[100*batch, nvar, patch_num, d_model_c
        
#         #对L维度的MLP
#         # y_t = y_t.permute(0,2,1) #[b,c,l]

#         # enc_out =  self.lin0(enc_out).permute(0,2,1)  #[b,c,l] 
#         # #对C维度的MLP
#         y_t = y_t #[b,l,c]
#         if enc_out.shape[-1] == self.dim:
#             enc_out =  self.lin0(enc_out)  #[b,l,c] 
#         else:
#             enc_out = y_t

#         #normal
#         #enc_out =  self.lin0(enc_out)  #[b,l,c] 

#         #ablation
#         # eps_pred = torch.cat((y_t, enc_out), dim=-1)  #[b,c,2l] or [b,l,2c]
#         eps_pred = y_t

#         eps_pred = F.relu(self.lin1(eps_pred, t)) #[b,c,2l] to [b,c,128]
#         residual = eps_pred
#         eps_pred = F.relu(self.lin2(eps_pred, t)) + residual
#         residual = eps_pred
#         eps_pred = F.relu(self.lin3(eps_pred, t)) + residual
#         eps_pred = self.lin4(eps_pred) #[b,c,128] to [b,c,l]
#         # eps_pred = eps_pred.permute(0,2,1) #satisfy the [b,l,c] output setting
#         return eps_pred



class MLPTime(nn.Module):
    def __init__(self, dim,feature_size, seq_len, dropout_p=0.2):
        super().__init__()
        data_dim = feature_size
        self.lin1 = nn.Linear(data_dim, 128)
        self.lin2 = nn.Linear(128, 128)
        self.lin3 = nn.Linear(128, 128)
        self.lin4 = nn.Linear(128, feature_size)
        
        self.feature_size = feature_size
        self.lin_dim = nn.Linear(128, dim)

        # ===== 添加Dropout层 =====
        self.dropout = nn.Dropout(dropout_p)


    def forward(self, eps_pred):
        # 第一层
        eps_pred = F.relu(self.lin1(eps_pred))
        eps_pred = self.dropout(eps_pred)

        # 第二层 残差块
        residual = eps_pred
        eps_pred = F.relu(self.lin2(eps_pred)) + residual
        eps_pred = self.dropout(eps_pred)

        # 第三层 残差块
        residual = eps_pred
        eps_pred = F.relu(self.lin3(eps_pred)) + residual
        eps_pred = self.dropout(eps_pred)

        latent = self.lin_dim(eps_pred)

        # 输出层不加激活+dropout
        eps_pred = self.lin4(eps_pred)
        
        return eps_pred,latent


# 外层包装类
class WrapperModel(nn.Module):
    def __init__(self, dim,feature_size, seq_len):
        super().__init__()
        # 核心结构：self.model 容器，内部属性 .model = MLPTime
        self.model = MLPTime(dim=dim,feature_size=feature_size, seq_len=seq_len)

    def forward(self, x, enc):
        # 示例：对外forward，内部调用mlp
        out = self.model.model(x, enc)
        return out