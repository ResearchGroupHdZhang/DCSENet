import json
import os


import numpy as np
import dill
import argparse
from torch.optim import Adam

from training_NLA import Test_NLA, Train_NLA
from modules import NLAModel

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, LlamaModel, DistilBertTokenizer, RobertaTokenizer
from transformers import LlamaForCausalLM, LlamaTokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

import deepspeed
from load_data import create_dataloaders, tokenize_fn

from modules.gnn import graph_batch_from_smile
from util import buildPrjSmiles


# os.environ['CUDA_VISIBLE_DEVICES'] = '6, 7'
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'


def set_seed():
    torch.manual_seed(1203)
    np.random.seed(2048)


def get_model_name(args):
    model_name = [
        f'dim_{args.dim}',  f'lr_{args.lr}', f'coef_{args.coef}',
        f'dp_{args.dp}', f'ddi_{args.target_ddi}'
    ]
    if args.embedding:
        model_name.append('embedding')
    return '-'.join(model_name)


def parse_args():
    parser = argparse.ArgumentParser('Experiment For DrugRec')

    parser.add_argument('--Test', action='store_true', help="evaluating mode")
    parser.add_argument('--dim', default=64, type=int, help='model dimension')
    parser.add_argument('--lr', default=5e-4, type=float, help='learning rate')
    # parser.add_argument('--lr', default=0.001, type=float, help='learning rate')
    parser.add_argument('--dp', default=0.7, type=float, help='dropout ratio')
    parser.add_argument('--dataset', default='MIMIC_3', type=str, help='choose dataset')
    # parser.add_argument('--dataset', default='MIMIC_4', type=str, help='choose dataset')
    parser.add_argument(
        '--model_name', type=str,
        help="the model name for training, if it's left blank,"
        " the code will generate a new model name on it own"
    )
    parser.add_argument(
        '--resume_path', type=str,
        help='path of well trained model, only for evaluating the model'
    )
    parser.add_argument(
        '--device', type=int, default=0,
        help='gpu id to run on, negative for cpu'
    )
    parser.add_argument(
        '--target_ddi', type=float, default=0.06,
        help='expected ddi for training'
    )
    parser.add_argument(
        '--coef', default=2.5, type=float,
        help='coefficient for DDI Loss Weight Annealing'
    )
    parser.add_argument(
        '--embedding', action='store_true',
        help='use embedding table for substructures' +
        'if it\'s not chosen, the substructure will be encoded by GNN'
    )
    parser.add_argument(
        '--epochs', default=20, type=int,
        help='the epochs for training'
    )
    parser.add_argument(
        '--fine_tuned_bert', default='../saved/bert_model/fine_tuned_bert', type=str,
        help='the fine tuned bert model file path'
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank passed by DeepSpeed")
    parser.add_argument("--deepspeed", type=str, help="Path to DeepSpeed config file")

    args = parser.parse_args()
    if args.Test and args.resume_path is None:
        raise FileNotFoundError('Can\'t Load Model Weight From Empty Dir')
    if args.model_name is None:
        args.model_name = get_model_name(args)


    return args



if __name__ == '__main__':
    set_seed()
    args = parse_args()
    print(args)
    if not torch.cuda.is_available() or args.device < 0:
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}')

    data_path = '../data/' + args.dataset + '/records_final.pkl'
    voc_path = '../data/' + args.dataset + '/voc_final.pkl'
    ddi_adj_path = '../data/' + args.dataset + '/ddi_A_final.pkl'
    ddi_mask_path = '../data/' + args.dataset + '/ddi_mask_H.pkl'
    molecule_path = '../data/' + args.dataset + '/idx2SMILES.pkl'
    substruct_smile_path = '../data/' + args.dataset + '/substructure_smiles.pkl'
    # ehr_adj_path = '../data/' + args.dataset + '/ehr_adj_final.pkl'
    med_text_path = '../data/' + args.dataset + '/idx_to_medText.pkl'
    data_process_path = '../data/' + args.dataset + '/process_data.pkl'
    # ehr_adj = dill.load(open(ehr_adj_path, 'rb'))
    med_ehr_adj_path = '../data/' + args.dataset + '/med_ehr_adj_final.pkl'
    diag_ehr_adj_path = '../data/' + args.dataset + '/diag_ehr_adj_final.pkl'
    proc_ehr_adj_path = '../data/' + args.dataset + '/proc_ehr_adj_final.pkl'
    med_ehr_adj = dill.load(open(med_ehr_adj_path, 'rb'))
    diag_ehr_adj = dill.load(open(diag_ehr_adj_path, 'rb'))
    proc_ehr_adj = dill.load(open(proc_ehr_adj_path, 'rb'))

    with open(ddi_adj_path, 'rb') as Fin:
        ddi_adj = torch.from_numpy(dill.load(Fin)).to(device)
    with open(ddi_mask_path, 'rb') as Fin:
        ddi_mask_H = torch.from_numpy(dill.load(Fin)).to(device)
    # records_final.pkl -> data:6350位病人数据，每位病人多次就诊记录 包括诊断编码、操作编码、药物编码（用id表示，与voc对应）
    with open(data_path, 'rb') as Fin:
        data = dill.load(Fin)
    with open(voc_path, 'rb') as Fin:
        voc = dill.load(Fin)
    with open(med_text_path, 'rb') as Fin:
        med_text_file = dill.load(Fin)
    # idx2SMILES.pkl -> molecule:编号：药物化学结构的文本描述
    with open(molecule_path, 'rb') as Fin:
        molecule = dill.load(Fin)


    # 从voc中取出diag_voc, pro_voc, med_voc
    diag_voc, pro_voc, med_voc = \
        voc['diag_voc'], voc['pro_voc'], voc['med_voc']
    voc_size = (
        len(diag_voc.idx2word),
        len(pro_voc.idx2word),
        len(med_voc.idx2word)
    )


    # 准备药物id，及文本信息
    med = [i for i in range(voc_size[2])]
    med = torch.tensor(med).to(device)
    med_text = [text for _, text in med_text_file.items()]

    # 通过“平均投影”，将药物高维smiles投影到低维空间（投影到只包含某种smiles是否存在的空间），再在低维空间计算平均值
    # smiles_list,药物化学结构的文本表示
    average_projection, smiles_list = \
        buildPrjSmiles(molecule, med_voc.idx2word, device)
    average_projection = average_projection.to(device)

    # 根据药物的分子结构的文本描述，构建分子图，
    # 包括三部分：edge_index、node_feat、edge_feat
    # 边引索：一个二维数组，两个维度分别代表边两边原子的编号
    # 原子的特征，特征包括：元素种类、隐含价、价电子、成键、电荷、杂化类型等
    # 边特征，包括：是否为单键或双键或三键、成环或芳香环、共轭
    molecule_graphs = graph_batch_from_smile(smiles_list)
    molecule_forward = {'batched_data': molecule_graphs.to(device)}
    molecule_para = {
        'num_layer': 4, 'emb_dim': 64, 'graph_pooling': 'mean',
        'drop_ratio': args.dp, 'gnn_type': 'gin', 'virtual_node': False
    }

    drug_data = {
        'ddi_mask_H': ddi_mask_H,
        'tensor_ddi_adj': ddi_adj,
        'mol_data': molecule_forward,
        'average_projection': average_projection
    }


    # 加载未经微调的BERT模型和分词器
    bert_model_path = '../LLM/BioBert'
    tokenizer = BertTokenizer.from_pretrained(bert_model_path)


    # bert_model = FineTuningModel(Encoder_model, device, emb_dim=768)
    bert_model = NLAModel(molecule_para, bert_model_path, med_ehr_adj, diag_ehr_adj, proc_ehr_adj, device)
    bert_model = bert_model.to(device)

    total_params = sum(p.numel() for p in bert_model.parameters())
    print(f"总参数量: {total_params:,}")


    if not os.path.exists(os.path.join('../saved', args.model_name)):
        os.makedirs(os.path.join('../saved', args.model_name))
    optimizer = Adam(bert_model.parameters(), lr=5e-5)

    med_text = tokenizer(med_text, return_tensors='pt', truncation=True, max_length=512, padding=True)

    # 划分数据集，2/3的数据作为训练集，1/6的测试集和验证集
    split_point = int(len(data) * 2 / 3)
    data_train = data[:split_point]
    eval_len = int(len(data[split_point:]) / 2)
    data_test = data[split_point:split_point + eval_len]
    data_eval = data[split_point + eval_len:]
    # data_train, data_eval, data_test = create_dataloaders(data_path)


    if args.Test:
        Test_NLA(bert_model, tokenizer, args.resume_path, device, data_test,
                  med, med_text,
                  voc_size, drug_data, ddi_adj, dataset_path=args.dataset)
    else:
        Train_NLA(bert_model, tokenizer, device, data_train, data_eval, data_test,
                   med, med_text,
                   voc_size, drug_data, ddi_adj, optimizer, args.target_ddi, dataset_path=args.dataset)





