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

class FineTurnedBertModel(nn.Module):
    def __init__(self, emb_dim, tokenizer, bert_model, device):
        super(FineTurnedBertModel, self).__init__()
        self.device = device
        self.text_emb_dim = 768
        self.emb_dim = emb_dim
        self.tokenizer = tokenizer
        self.bert_model = bert_model
        FF = [
            nn.Linear(self.text_emb_dim, self.emb_dim * 4),
            nn.ReLU(),
            nn.Linear(self.emb_dim * 4, self.emb_dim * 2),
            nn.ReLU(),
            nn.Linear(self.emb_dim * 2, self.emb_dim)
        ]
        self.FF_patient = torch.nn.Sequential(*FF)
        self.FF_med = torch.nn.Sequential(*FF)
        self.relation_extract = torch.nn.Sequential(
            nn.Linear(self.emb_dim * 2, self.emb_dim),
            nn.Softmax()
        )


    def forward(self, med, medication_text, patient_data, ddi_mask_H, tensor_ddi_adj):
        # 对患者文本进行处理
        # 对患者文本进行编码
        # 获取患者的文本表征
        patient_text = patient_data[-1][3]
        patient_input = self.tokenizer(patient_text, return_tensors='pt', truncation=True, padding=True, max_length=128)
        patient_input = patient_input.to(self.device)
        patient_outputs = self.bert_model(**patient_input)
        patient_embedding = patient_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        patient_repr = self.FF_patient(patient_embedding)

        # 对药物文本进行处理
        # 对药物文本进行编码
        # 获取药物的文本表征
        medication_input = self.tokenizer(medication_text, return_tensors='pt', truncation=True, padding=True, max_length=128)
        medication_input = medication_input.to(self.device)
        medication_outputs = self.bert_model(**medication_input)
        medication_embedding = medication_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        med_repr = self.FF_med(medication_embedding)

        # 患者表征和药物的关系抽取
        # patient_repr = patient_repr.repeat(len(medication_text), 1)
        # patient_med_repr = torch.cat([patient_repr, med_repr], dim=-1)
        # relations = self.relation_extract(patient_med_repr)

        score = torch.matmul(patient_repr, med_repr.t())
        neg_pred_prob = torch.sigmoid(score)
        neg_pred_prob = torch.matmul(neg_pred_prob.t(), neg_pred_prob)
        batch_neg = 0.0005 * neg_pred_prob.mul(tensor_ddi_adj).sum()

        return score, batch_neg

