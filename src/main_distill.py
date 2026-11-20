import os
import pickle
import random
from collections import defaultdict

import torch
import numpy as np
import dill
import pickle as pkl
import argparse
from torch.optim import Adam
from modules import SSPNetModel, FineTurnedBertModel, FineTuningModel
from modules.gnn import graph_batch_from_smile
from load_data import tokenize_fn
from util import buildPrjSmiles
from training import Test, Train_distill

import torch
from transformers import BertTokenizer, BertModel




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
        '--device', type=int, default=1,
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
        '--epochs', default=50, type=int,
        help='the epochs for training'
    )
    parser.add_argument(
        '--fine_tuned_bert', default='../saved/bert_model/fine_tuned_bert', type=str,
        help='the fine tuned bert model file path'
    )

    args = parser.parse_args()
    if args.Test and args.resume_path is None:
        raise FileNotFoundError('Can\'t Load Model Weight From Empty Dir')
    if args.model_name is None:
        args.model_name = get_model_name(args)

    return args


def dataset_ddi(data, ddi_A):
    data_iterator = iter(data)
    all_cnt = 0
    dd_cnt = 0
    for patient in data_iterator:
        for adm in patient:
            med_code_set = adm[2]
            for i, med_i in enumerate(med_code_set):
                for j, med_j in enumerate(med_code_set):
                    if j <= i:
                        continue
                    all_cnt += 1
                    if ddi_A[med_i, med_j] == 1 or ddi_A[med_j, med_i] == 1:
                        dd_cnt += 1
    if all_cnt == 0:
        return 0
    else:
       return dd_cnt / all_cnt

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
    ehr_adj_path = '../data/' + args.dataset + '/ehr_adj_final.pkl'
    med_text_path = '../data/' + args.dataset + '/idx_to_medText.pkl'
    ehr_adj = dill.load(open(ehr_adj_path, 'rb'))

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

    # drug_data = {
    #     'ddi_mask_H': ddi_mask_H,
    #     'tensor_ddi_adj': ddi_adj,
    # }
    # drug_data = {
    #     'substruct_data': substruct_forward,
    #     'mol_data': molecule_forward,
    #     'ddi_mask_H': ddi_mask_H,
    #     'tensor_ddi_adj': ddi_adj,
    #     'average_projection': average_projection
    # }

    # bert_model_path = '../LLM/BioBert'
    # bert_model_path = '../LLM/bert-base-uncased'
    bert_model_path = '../LLM/BioBert'
    # bert_model_path = '../LLM/BlueBert'
    # bert_model_path = '../LLM/ClinicalBert'
    # bert_model_path = '../LLM/Pubmedbert-base-embedding'
    # bert_model_path = '../LLM/roberta-base'
    # bert_model_path = '../LLM/Bio_clinicalBert'
    # parameter_path = "../saved/bert_model/best_fine/Bio_Epoch_8_TARGET_0.06_JA_0.5504_DDI_0.0855.pth"
    parameter_path = "../saved/bert_model/best_fine/MIMIC4_Epoch_18_TARGET_0.06_JA_0.4980_DDI_0.0825.pth"
    # parameter_path = "../saved/bert_model/best_fine/PubMed_Epoch_10_TARGET_0.06_JA_0.5525_DDI_0.0812.pth"
    tokenizer = BertTokenizer.from_pretrained(bert_model_path)
    bert_model = FineTuningModel(bert_model_path, device)
    trainable_weights = torch.load(parameter_path, map_location=device)
    bert_model.load_state_dict(trainable_weights, strict=False)
    bert_model = bert_model.to(device)
    # 冻结BERT模型的参数
    for param in bert_model.parameters():
        param.requires_grad = False

    model = SSPNetModel(
        # global_para=molecule_para, substruct_para=substruct_para,
        # global_dim=args.dim, substruct_dim=args.dim,
        emb_dim=args.dim,
        ehr_adj=ehr_adj, ddi_adj=ddi_adj,
        voc_size=voc_size,
        # tokenizer=tokenizer, bert_model=bert_model,
        use_embedding=args.embedding, device=device, dropout=args.dp
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")


    # data_process_path = '../data/' + args.dataset + '/process_data.pkl'
    # if os.path.exists(data_process_path):
    #     data = dill.load(open(data_process_path, 'rb'))
    # else:
    #     data = tokenize_fn(data, tokenizer)
    #     with open(data_process_path, 'wb') as f:
    #         dill.dump(data, f)
    med_text = tokenizer(med_text, return_tensors='pt', truncation=True, max_length=512, padding=True)

    # 划分数据集，2/3的数据作为训练集，1/6的测试集和验证集
    split_point = int(len(data) * 2 / 3)
    data_train = data[:split_point]
    eval_len = int(len(data[split_point:]) / 2)
    data_test = data[split_point:split_point + eval_len]
    data_eval = data[split_point + eval_len:]


    if args.Test:
        Test(model, args.resume_path, device, data_test, med, voc_size, ddi_mask_H, ddi_adj, dataset_path=args.dataset, tokenizer=tokenizer, bert_model=bert_model, med_text=med_text)
    else:
        if not os.path.exists(os.path.join('../saved', args.model_name)):
            os.makedirs(os.path.join('../saved', args.model_name))
        log_dir = os.path.join('../saved', args.model_name)
        optimizer = Adam(model.parameters(), lr=args.lr)
        Train_distill(
            model, tokenizer, bert_model, device, data_train, data_eval, data_test, med, med_text, voc_size, ddi_mask_H, ddi_adj,
            optimizer, log_dir, args.coef, args.target_ddi, EPOCH=args.epochs, dataset_path=args.dataset
        )




