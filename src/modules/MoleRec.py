import copy

from .SetTransformer import SAB
from .gnn import GNNGraph

import numpy as np
import torch.nn as nn
import torch.nn.functional as F

import torch
import math
import os
import random

from .layers import GraphConvolution
from .SetTransformer import SAB, PMA, MAB, Encoder_SAB

# 降维可视化：
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# bert
import torch
# import torch.nn as nn
from transformers import BertModel, BertTokenizer, DistilBertModel
from transformers import LlamaForCausalLM, LlamaTokenizer, LlamaModel
from peft import LoraConfig, get_peft_model
from torch.cuda.amp import autocast

from torch.nn.functional import cosine_similarity



class GCN(nn.Module):
    def __init__(self, voc_size, emb_dim, ehr_adj, ddi_adj, device=torch.device('cpu:0')):
        super(GCN, self).__init__()
        self.voc_size = voc_size
        self.emb_dim = emb_dim
        self.device = device
        ddi_adj = ddi_adj.cpu()
        ehr_adj = self.normalize(ehr_adj + np.eye(ehr_adj.shape[0]))
        ddi_adj = self.normalize(ddi_adj + np.eye(ddi_adj.shape[0]))

        self.ehr_adj = torch.FloatTensor(ehr_adj).to(device)
        self.ddi_adj = torch.FloatTensor(ddi_adj).to(device)
        self.x = torch.eye(voc_size).to(device)

        self.gcn1 = GraphConvolution(voc_size, emb_dim)
        self.dropout = nn.Dropout(p=0.3)
        self.gcn2 = GraphConvolution(emb_dim, emb_dim)
        self.gcn3 = GraphConvolution(emb_dim, emb_dim)

    def forward(self):
        ehr_node_embedding = self.gcn1(self.x, self.ehr_adj)
        ddi_node_embedding = self.gcn1(self.x, self.ddi_adj)

        ehr_node_embedding = F.relu(ehr_node_embedding)
        ddi_node_embedding = F.relu(ddi_node_embedding)
        ehr_node_embedding = self.dropout(ehr_node_embedding)
        ddi_node_embedding = self.dropout(ddi_node_embedding)

        ehr_node_embedding = self.gcn2(ehr_node_embedding, self.ehr_adj)
        ddi_node_embedding = self.gcn3(ddi_node_embedding, self.ddi_adj)
        return ehr_node_embedding, ddi_node_embedding

    def normalize(self, mx):
        """Row-normalize sparse matrix"""
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = np.diagflat(r_inv)
        mx = r_mat_inv.dot(mx)
        return mx

class AdjAttenAgger(torch.nn.Module):
    def __init__(self, Qdim, Kdim, mid_dim, *args, **kwargs):
        super(AdjAttenAgger, self).__init__(*args, **kwargs)
        self.model_dim = mid_dim
        self.Qdense = torch.nn.Linear(Qdim, mid_dim)
        self.Kdense = torch.nn.Linear(Kdim, mid_dim)
        # self.use_ln = use_ln

    def forward(self, main_feat, other_feat, mask=None):
        Q = self.Qdense(main_feat)
        K = self.Kdense(other_feat)
        Attn = torch.matmul(Q, K.transpose(0, 1)) / math.sqrt(self.model_dim)
        # Q = main_feat
        # K = other_feat
        # Attn = torch.nn.functional.cosine_similarity(Q, K)
        # Attn[Attn < 0] = -1e9

        if mask is not None:
            Attn = torch.masked_fill(Attn, mask, -(1 << 32))

        # Attn = torch.softmax(Attn, dim=-1)

        return Attn


class MedTransformerDecoder_1(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 layer_norm_eps=1e-5) -> None:
        super(MedTransformerDecoder_1, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.m2d_multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.m2m_multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = nn.ReLU()
        self.nhead = nhead

    def forward(self, input_med, input_disease_embdding):

        x = input_med
        x = self.norm1(x + self.self_block(x, attn_mask=None))
        d, attn_weights_d = self._m2d_mha_block(x, input_disease_embdding, attn_mask=None)
        x = self.norm2(x + d)
        # x = self.norm2(x + self._m2d_mha_block(x, input_disease_embdding, attn_mask=None)
        #                  + self._m2p_mha_block(x, input_proc_embedding, attn_mask=None))
        x = self.norm3(x + self._ff_block(x))

        return x

    def self_block(self, x, attn_mask):
        x = self.self_attn(x, x, x, attn_mask=attn_mask, need_weights=False)[0]
        return self.dropout1(x)

    def _m2d_mha_block(self, x, mem, attn_mask):
        attn_output, attn_weights = self.m2d_multihead_attn(x, mem, mem,
                                                            attn_mask=attn_mask,
                                                            need_weights=True,
                                                            average_attn_weights=False)
        x = attn_output
        # 注意力权重存储在 attn_weights 中，可以根据需要进行处理或记录
        return self.dropout2(x), attn_weights

    def _m2p_mha_block(self, x, mem, attn_mask):
        attn_output, attn_weights = self.m2p_multihead_attn(x, mem, mem,
                                                            attn_mask=attn_mask,
                                                            need_weights=True,
                                                            average_attn_weights=False)
        x = attn_output
        # 注意力权重存储在 attn_weights 中，可以根据需要进行处理或记录
        return self.dropout2(x), attn_weights

    def _m2m_mha_block(self, x, mem, attn_mask):
        x = self.m2m_multihead_attn(x, mem, mem,
                                    attn_mask=attn_mask,
                                    need_weights=False)[0]
        return self.dropout2(x)


    # feed forward block
    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)


class MedTransformerDecoder_2(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 layer_norm_eps=1e-5) -> None:
        super(MedTransformerDecoder_2, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.m2d_multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.m2p_multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.m2m_multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = nn.ReLU()
        self.nhead = nhead

    def forward(self, input_med, input_disease_embdding=None, input_proc_embedding=None):

        x = input_med
        x = self.norm1(x + self.self_block(x, attn_mask=None))
        d, attn_weights_d = self._m2d_mha_block(x, input_disease_embdding, attn_mask=None)
        p, attn_weights_p = self._m2p_mha_block(x, input_proc_embedding, attn_mask=None)
        x = self.norm2(x + d + p)
        # x = self.norm2(x + self._m2d_mha_block(x, input_disease_embdding, attn_mask=None)
        #                  + self._m2p_mha_block(x, input_proc_embedding, attn_mask=None))
        x = self.norm3(x + self._ff_block(x))

        return x

    def self_block(self, x, attn_mask):
        x = self.self_attn(x, x, x, attn_mask=attn_mask, need_weights=False)[0]
        return self.dropout1(x)

    def _m2d_mha_block(self, x, mem, attn_mask):
        attn_output, attn_weights = self.m2d_multihead_attn(x, mem, mem,
                                                            attn_mask=attn_mask,
                                                            need_weights=True,
                                                            average_attn_weights=False)
        x = attn_output
        # 注意力权重存储在 attn_weights 中，可以根据需要进行处理或记录
        return self.dropout2(x), attn_weights

    def _m2p_mha_block(self, x, mem, attn_mask):
        attn_output, attn_weights = self.m2p_multihead_attn(x, mem, mem,
                                                            attn_mask=attn_mask,
                                                            need_weights=True,
                                                            average_attn_weights=False)
        x = attn_output
        # 注意力权重存储在 attn_weights 中，可以根据需要进行处理或记录
        return self.dropout2(x), attn_weights

    def _m2m_mha_block(self, x, mem, attn_mask):
        x = self.m2m_multihead_attn(x, mem, mem,
                                    attn_mask=attn_mask,
                                    need_weights=False)[0]
        return self.dropout2(x)


    # feed forward block
    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)

from sklearn.manifold import MDS  # 用于从距离矩阵生成空间坐标
class SpatialCooccurrenceEncoding(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2, spatial_dim=2):
        super().__init__()
        self.d_model = d_model
        self.spatial_dim = spatial_dim  # 虚拟空间维度（2D或3D）

        # Transformer编码器
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True),
            num_layers=num_layers
        )

        # 从空间坐标生成位置编码的映射网络
        self.coord_to_encoding = nn.Sequential(
            nn.Linear(spatial_dim, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model)
        )

    def _frequency_to_distance(self, cooccur_matrix):
        """将共现频率矩阵转换为距离矩阵（频率越高，距离越近）"""
        # 防止除零（频率为0时设为一个大距离）
        eps = 1e-6
        distance_matrix = 1.0 / (cooccur_matrix + eps)

        # 归一化距离到[0,1]范围
        max_dist = distance_matrix.max()
        min_dist = distance_matrix.min()
        if max_dist > min_dist:
            distance_matrix = (distance_matrix - min_dist) / (max_dist - min_dist)

        return distance_matrix

    def _distance_to_coords(self, distance_matrix):
        """从距离矩阵生成空间坐标（使用MDS算法）"""
        n = distance_matrix.shape[0]
        if n <= 1:
            # 单一疾病时，坐标设为原点
            return torch.zeros(n, self.spatial_dim, device=distance_matrix.device)

        # 转换为numpy用于MDS计算
        dist_np = distance_matrix

        # 使用MDS将距离矩阵映射到空间坐标
        mds = MDS(n_components=self.spatial_dim, dissimilarity='precomputed', random_state=42)
        coords = mds.fit_transform(dist_np)  # 形状: [n, spatial_dim]

        # 转换回torch张量
        return torch.tensor(coords, dtype=torch.float32, device=distance_matrix.device)

    def _spatial_position_encoding(self, coords):
        """基于空间坐标生成位置编码"""
        # 坐标归一化到[-1,1]，增强稳定性
        coords = coords / (coords.norm(dim=1, keepdim=True).max() + 1e-8)

        # 通过映射网络生成与d_model同维度的编码
        encoding = self.coord_to_encoding(coords)  # 形状: [n, d_model]
        return encoding

    def forward(self, disease_embeddings, cooccur_matrix):
        """
        参数:
            disease_embeddings: 疾病嵌入 [batch_size, n, d_model]
            cooccur_matrix: 共现矩阵 [batch_size, n, n]
        返回:
            编码后的特征 [batch_size, n, d_model]
        """
        batch_size, n, _ = disease_embeddings.shape
        fused_embeddings = []


        # 1. 共现频率→距离矩阵（高频→近距离）
        dist_matrix = self._frequency_to_distance(cooccur_matrix)

        # 2. 距离矩阵→空间坐标（MDS映射）
        coords = self._distance_to_coords(dist_matrix)
        coords = coords.to(disease_embeddings.device)

        # 3. 空间坐标→位置编码
        spatial_encoding = self._spatial_position_encoding(coords)

        # 4. 融合疾病嵌入与空间编码
        fused = disease_embeddings + spatial_encoding

        output = self.transformer_encoder(fused)

        return output

# '''
class FineTuningModel(nn.Module):
    def __init__(self, model_path, med_ehr_adj, diag_ehr_adj, proc_ehr_adj, device, nhead=4, freeze_last_n=3, dropout_rate=0.1):
        super().__init__()
        # todo: bert model
        # 冻结前n层，只保留后面几层
        self.model = BertModel.from_pretrained(model_path)
        # self.model = RobertaModel.from_pretrained(model_path)
        # self.model = DistilBertModel.from_pretrained(model_path)
        total_layers = len(self.model.base_model.encoder.layer)
        for i in range(total_layers - freeze_last_n):
            for param in self.model.base_model.encoder.layer[i].parameters():
                param.requires_grad = False
        # for param in self.model.parameters():
        #     param.requires_grad = False
        #
        # total_layers = len(self.model.base_model.transformer.layer)
        # for i in range(total_layers - freeze_last_n):
        #     for param in self.model.base_model.transformer.layer[i].parameters():
        #         param.requires_grad = False

        self.emb_dim = 768
        self.device = device

        self.decoder1 = MedTransformerDecoder_1(self.emb_dim, nhead)
        self.decoder2 = MedTransformerDecoder_2(self.emb_dim, nhead)

        hidden_extractor = [
            nn.Linear(self.emb_dim, 256),
            nn.Dropout(dropout_rate),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Dropout(dropout_rate),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        ]
        self.predictor1 = nn.Sequential(*hidden_extractor)
        self.predictor2 = nn.Sequential(*hidden_extractor)
        self.classifier = nn.Linear(128, 1)
        # self.classifier = nn.Linear(64, 1)

        self.med_co = med_ehr_adj
        self.diag_co = diag_ehr_adj
        self.proc_co = proc_ehr_adj
        self.encoders = torch.nn.ModuleList([
            SpatialCooccurrenceEncoding(d_model=self.emb_dim, nhead=4, num_layers=2, spatial_dim=2),
            SpatialCooccurrenceEncoding(d_model=self.emb_dim, nhead=4, num_layers=2, spatial_dim=2),
            SpatialCooccurrenceEncoding(d_model=self.emb_dim, nhead=4, num_layers=2, spatial_dim=2),
        ])


    def forward(self, input_seq, drug_inputs, diag_inputs, proc_inputs, patient_inputs=None):
        """
        输入:
            drug_inputs: {input_ids, attention_mask} 药物描述batch
            patient_inputs: {input_ids, attention_mask} 患者文本batch
        """
        patient_data = input_seq
        diag_ID = patient_data[-1][0]
        proc_ID = patient_data[-1][1]
        attn_weights_diag = None
        attn_weights_proc = None
        # 编码药物描述 [batch, drug_seq_len, 768]

        drug_inputs = drug_inputs.to(self.device)
        diag_inputs = diag_inputs.to(self.device)
        proc_inputs = proc_inputs.to(self.device)
        patient_inputs = patient_inputs.to(self.device)


        drug_features = self.model(**drug_inputs).last_hidden_state
        drug_emb = drug_features[:, 0, :].unsqueeze(0)
        med_co = self.med_co
        # drug_emb = self.encoders[0](drug_emb, med_co)
        patient_diag_features = self.model(**diag_inputs).last_hidden_state
        diag_emb = patient_diag_features[:, 0, :].unsqueeze(0)
        diag_co = self.diag_co[np.ix_(diag_ID, diag_ID)]
        # diag_emb = self.encoders[1](diag_emb, diag_co)
        patient_proc_features = self.model(**proc_inputs).last_hidden_state
        proc_emb = patient_proc_features[:, 0, :].unsqueeze(0)
        proc_co = self.proc_co[np.ix_(proc_ID, proc_ID)]
        # proc_emb = self.encoders[2](proc_emb, proc_co)
        patient_features = self.model(**patient_inputs).last_hidden_state
        patient_emb = patient_features[:, 0, :].unsqueeze(0)

        hidden1 = self.decoder1(drug_emb, patient_emb)
        hidden1 = hidden1.squeeze(0)
        hidden1 = self.predictor1(hidden1)

        hidden2 = self.decoder2(drug_emb, diag_emb, proc_emb)
        hidden2 = hidden2.squeeze(0)
        hidden2 = self.predictor2(hidden2)

        hidden = torch.cat([hidden1, hidden2], dim=-1)

        logits = self.classifier(hidden).t()  # [131, 128]

        return logits


    def get_trainable_state_dict(self):
        """返回可训练参数的state_dict"""
        return {k: v for k, v in self.named_parameters() if v.requires_grad}


class FineTuningModel_eICU(nn.Module):
    def __init__(self, model_path, med_ehr_adj, diag_ehr_adj, device, nhead=4, freeze_last_n=3,
                 dropout_rate=0.1):
        super().__init__()
        # todo: bert model
        # 冻结前n层，只保留后面几层
        self.model = BertModel.from_pretrained(model_path)
        # self.model = RobertaModel.from_pretrained(model_path)
        # self.model = DistilBertModel.from_pretrained(model_path)
        total_layers = len(self.model.base_model.encoder.layer)
        for i in range(total_layers - freeze_last_n):
            for param in self.model.base_model.encoder.layer[i].parameters():
                param.requires_grad = False
        # for param in self.model.parameters():
        #     param.requires_grad = False
        #
        # total_layers = len(self.model.base_model.transformer.layer)
        # for i in range(total_layers - freeze_last_n):
        #     for param in self.model.base_model.transformer.layer[i].parameters():
        #         param.requires_grad = False

        self.emb_dim = 768
        self.device = device

        self.decoder1 = MedTransformerDecoder_1(self.emb_dim, nhead)
        self.decoder2 = MedTransformerDecoder_1(self.emb_dim, nhead)

        hidden_extractor = [
            nn.Linear(self.emb_dim, 256),
            nn.Dropout(dropout_rate),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Dropout(dropout_rate),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        ]
        self.predictor1 = nn.Sequential(*hidden_extractor)
        self.predictor2 = nn.Sequential(*hidden_extractor)
        self.classifier = nn.Linear(128, 1)
        # self.classifier = nn.Linear(64, 1)

        self.med_co = med_ehr_adj
        self.diag_co = diag_ehr_adj
        self.encoders = torch.nn.ModuleList([
            SpatialCooccurrenceEncoding(d_model=self.emb_dim, nhead=4, num_layers=2, spatial_dim=2),
            SpatialCooccurrenceEncoding(d_model=self.emb_dim, nhead=4, num_layers=2, spatial_dim=2),
        ])

    def forward(self, input_seq, drug_inputs, diag_inputs, patient_inputs):
        """
        输入:
            drug_inputs: {input_ids, attention_mask} 药物描述batch
            patient_inputs: {input_ids, attention_mask} 患者文本batch
        """
        patient_data = input_seq
        diag_ID = patient_data[-1][0]
        proc_ID = patient_data[-1][1]
        attn_weights_diag = None
        attn_weights_proc = None
        # 编码药物描述 [batch, drug_seq_len, 768]

        drug_inputs = drug_inputs.to(self.device)
        diag_inputs = diag_inputs.to(self.device)
        patient_inputs = patient_inputs.to(self.device)

        drug_features = self.model(**drug_inputs).last_hidden_state
        drug_emb = drug_features[:, 0, :].unsqueeze(0)
        med_co = self.med_co
        # drug_emb = self.encoders[0](drug_emb, med_co)
        patient_diag_features = self.model(**diag_inputs).last_hidden_state
        diag_emb = patient_diag_features[:, 0, :].unsqueeze(0)
        diag_co = self.diag_co[np.ix_(diag_ID, diag_ID)]
        # diag_emb = self.encoders[1](diag_emb, diag_co)
        patient_features = self.model(**patient_inputs).last_hidden_state
        patient_emb = patient_features[:, 0, :].unsqueeze(0)

        hidden1 = self.decoder1(drug_emb, patient_emb)
        hidden1 = hidden1.squeeze(0)
        hidden1 = self.predictor1(hidden1)

        hidden2 = self.decoder2(drug_emb, diag_emb)
        hidden2 = hidden2.squeeze(0)
        hidden2 = self.predictor2(hidden2)

        hidden = torch.cat([hidden1, hidden2], dim=-1)

        logits = self.classifier(hidden).t()  # [131, 128]

        return logits

    def get_trainable_state_dict(self):
        """返回可训练参数的state_dict"""
        return {k: v for k, v in self.named_parameters() if v.requires_grad}