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

# from gnn import GNNGraph

from collections.abc import Sequence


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
    def __init__(self, Qdim, Kdim, mid_dim, device, *args, **kwargs):
        super(AdjAttenAgger, self).__init__(*args, **kwargs)
        self.model_dim = mid_dim
        self.Qdense = torch.nn.Linear(Qdim, mid_dim)
        self.Kdense = torch.nn.Linear(Kdim, mid_dim)
        # self.use_ln = use_ln
        self.device = device
        self.drug_projection = torch.nn.Linear(Kdim, mid_dim)

    def forward(self, main_feat, other_feat, fix_feat=None, mask=None):
        # import pdb;pdb.set_trace()

        # main_feat shape :  torch.Size([bs, 768])
        # other_feat shape :  torch.Size([bs, 3, 768])
        # fix_feat shape :  torch.Size([bs, 3])

        Q = self.Qdense(main_feat)
        K = self.Kdense(other_feat)
        Q = Q.unsqueeze(-2)
        Attn = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(self.model_dim)

        # Q.shape : torch.Size([bs, 1, 256])
        # K.shape : torch.Size([bs, 3, 256])
        # K.transpose(1, 2).shape : torch.Size([bs, 256, 3])
        # Attn.shape : torch.Size([bs, 1, 3])

        Attn = Attn.squeeze(1)

        if mask is not None:
            Attn = Attn + mask
            # mask = mask.to(self.device)
            # Attn = torch.masked_fill(Attn, mask, -(1 << 32))

        Attn = torch.softmax(Attn, dim=-1)  # Attn.shape :  torch.Size([bs, 131, 3])
        # print(Attn[0])
        # print(mask[0])

        Attn = Attn.unsqueeze(-2)
        # import pdb;pdb.set_trace()

        # batch_size = fix_feat.shape[0]
        # feature_size = fix_feat.shape[1]
        # # fix_feat = torch.diag(fix_feat)
        # fix_feat_expand = fix_feat.unsqueeze(1).repeat(1, feature_size, 1)
        # mask = torch.eye(feature_size).unsqueeze(0).repeat(batch_size, 1, 1).to(self.device)

        # fix_feat = fix_feat_expand * mask   # fix_feat.shape :  torch.Size([bs, 3, 3])

        # other_feat = torch.matmul(fix_feat, other_feat)   # other_feat.shape :  torch.Size([bs, 3, 64])
        # import pdb;pdb.set_trace()
        O = self.drug_projection(torch.bmm(Attn, other_feat).squeeze(-2))  # O.shape :  torch.Size([bs, 131, 64])
        return O, Attn


class AdjAttenAgger_no_projection(torch.nn.Module):
    def __init__(self, Qdim, Kdim, mid_dim, device, *args, **kwargs):
        super(AdjAttenAgger_no_projection, self).__init__(*args, **kwargs)
        self.model_dim = mid_dim
        self.Qdense = torch.nn.Linear(Qdim, mid_dim)
        self.Kdense = torch.nn.Linear(Kdim, mid_dim)
        # self.use_ln = use_ln
        self.device = device
        self.drug_projection = torch.nn.Linear(Kdim, mid_dim)

    def forward(self, main_feat, other_feat, fix_feat=None, mask=None):
        # import pdb;pdb.set_trace()

        # main_feat shape :  torch.Size([bs, 768])
        # other_feat shape :  torch.Size([bs, 3, 768])
        # fix_feat shape :  torch.Size([bs, 3])

        Q = self.Qdense(main_feat)
        K = self.Kdense(other_feat)
        Q = Q.unsqueeze(-2)
        Attn = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(self.model_dim)

        # Q.shape : torch.Size([bs, 1, 256])
        # K.shape : torch.Size([bs, 3, 256])
        # K.transpose(1, 2).shape : torch.Size([bs, 256, 3])
        # Attn.shape : torch.Size([bs, 1, 3])

        Attn = Attn.squeeze(1)

        if mask is not None:
            Attn = Attn + mask
            # mask = mask.to(self.device)
            # Attn = torch.masked_fill(Attn, mask, -(1 << 32))

        Attn = torch.softmax(Attn, dim=-1)  # Attn.shape :  torch.Size([bs, 131, 3])
        # print(Attn[0])
        # print(mask[0])

        Attn = Attn.unsqueeze(-2)

        # batch_size = fix_feat.shape[0]
        # feature_size = fix_feat.shape[1]
        # # fix_feat = torch.diag(fix_feat)
        # fix_feat_expand = fix_feat.unsqueeze(1).repeat(1, feature_size, 1)
        # mask = torch.eye(feature_size).unsqueeze(0).repeat(batch_size, 1, 1).to(self.device)

        # fix_feat = fix_feat_expand * mask   # fix_feat.shape :  torch.Size([bs, 3, 3])

        # other_feat = torch.matmul(fix_feat, other_feat)   # other_feat.shape :  torch.Size([bs, 3, 64])

        O = torch.bmm(Attn, other_feat).squeeze(-2)  # O.shape :  torch.Size([bs, 131, 64])
        return O


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, batch_norm=False, activation="relu", dropout=0):
        super(MLP, self).__init__()

        if not isinstance(hidden_dims, Sequence):
            hidden_dims = [hidden_dims]
        self.dims = [input_dim] + hidden_dims

        if isinstance(activation, str):
            self.activation = getattr(F, activation)
        else:
            self.activation = activation
        if dropout:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = None

        self.layers = nn.ModuleList()
        for i in range(len(self.dims) - 1):
            self.layers.append(nn.Linear(self.dims[i], self.dims[i + 1]))
        if batch_norm:
            self.batch_norms = nn.ModuleList()
            for i in range(len(self.dims) - 2):
                self.batch_norms.append(nn.BatchNorm1d(self.dims[i + 1]))
        else:
            self.batch_norms = None

    def forward(self, input):
        layer_input = input

        for i, layer in enumerate(self.layers):
            hidden = layer(layer_input)
            if i < len(self.layers) - 1:
                if self.batch_norms:
                    x = hidden.flatten(0, -2)
                    hidden = self.batch_norms[i](x).view_as(hidden)
                hidden = self.activation(hidden)
                if self.dropout:
                    hidden = self.dropout(hidden)
            if hidden.shape == layer_input.shape:
                hidden = hidden + layer_input
            layer_input = hidden

        return hidden

# '''
class NLAModel(nn.Module):
    def __init__(self, global_para, model_path, med_ehr_adj, diag_ehr_adj, proc_ehr_adj, device, nhead=4, freeze_last_n=3, dropout_rate=0.1):
        super().__init__()
        # todo: bert model
        # 冻结前n层，只保留后面几层
        self.text_dim = 768
        self.K_emb_dim = 256
        self.device = device

        self.model = BertModel.from_pretrained(model_path)
        for param in self.model.parameters():
            param.requires_grad = False

        self.global_encoder = GNNGraph(**global_para)

        self.dsp_aggregator = AdjAttenAgger_no_projection(self.text_dim, self.text_dim, self.K_emb_dim, device)

        self.proj_dsp = nn.Sequential(
            nn.Linear(2 * self.text_dim, self.text_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )

        self.aggregator = AdjAttenAgger(self.text_dim, self.text_dim, self.K_emb_dim, device)

        self.text2latent = MLP(self.text_dim, [self.K_emb_dim, self.K_emb_dim], batch_norm=False, activation="gelu",
                          dropout=dropout_rate)
        self.mol2latent = MLP(self.text_dim + 64, [self.K_emb_dim, self.K_emb_dim], batch_norm=False, activation="gelu",
                         dropout=dropout_rate)


    def forward(self, drug_inputs, diag_inputs, proc_inputs, patient_inputs, patient_his_drug,
                ddi_mask_H, tensor_ddi_adj, mol_data, average_projection):
        """
        输入:
            drug_inputs: {input_ids, attention_mask} 药物描述batch
            patient_inputs: {input_ids, attention_mask} 患者文本batch
        """
        # 编码药物描述 [batch, drug_seq_len, 768]

        drug_inputs = drug_inputs.to(self.device)
        diag_inputs = diag_inputs.to(self.device)
        proc_inputs = proc_inputs.to(self.device)
        patient_inputs = patient_inputs.to(self.device)
        patient_his_drug = patient_his_drug.to(self.device)


        drug_features = self.model(**drug_inputs).last_hidden_state
        drug_emb = drug_features[:, 0, :].unsqueeze(0)
        patient_diag_features = self.model(**diag_inputs).last_hidden_state
        diag_emb = patient_diag_features[:, 0, :].unsqueeze(0)
        patient_proc_features = self.model(**proc_inputs).last_hidden_state
        proc_emb = patient_proc_features[:, 0, :].unsqueeze(0)
        patient_features = self.model(**patient_inputs).last_hidden_state
        patient_emb = patient_features[:, 0, :].unsqueeze(0)
        patient_his_drug_features = self.model(**patient_his_drug).last_hidden_state
        patient_his_drug_emb = patient_his_drug_features[:, 0, :].unsqueeze(0)

        description_repr_input = patient_emb.squeeze(0)
        attn_dsp = self.dsp_aggregator(description_repr_input, torch.cat(
            [diag_emb, proc_emb],
            dim=1), mask=None)
        description_repr = torch.cat([description_repr_input, attn_dsp], dim=-1)
        description_repr = self.proj_dsp(description_repr)

        his_med_repr, _ = self.aggregator(description_repr, patient_his_drug_emb, mask=None)

        description_repr = self.text2latent(description_repr)

        global_embeddings = self.global_encoder(**mol_data)  # 对应论文Graph Neural Network
        global_embeddings = torch.mm(average_projection, global_embeddings)
        med_rep = torch.cat([drug_emb.squeeze(0), global_embeddings], dim=1)
        med_rep = self.mol2latent(med_rep)

        description_repr = description_repr + his_med_repr

        result = torch.mm(description_repr, med_rep.t())

        return result


    def get_trainable_state_dict(self):
        """返回可训练参数的state_dict"""
        return {k: v for k, v in self.named_parameters() if v.requires_grad}
