import os
import pickle
import random

import torch
import numpy as np
from torch import nn

from util import llprint, multi_label_metric, ddi_rate_score, get_n_params
import time
from collections import defaultdict
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.nn.functional import multilabel_margin_loss
import math
import dill

import torch
from transformers import BertTokenizer, BertModel

def bert_eval_one_epoch(args, bert_model, tokenizer, med, med_text,
                        data_eval, voc_size, drug_data,
                        DDI_store_path, ddi_adj, device):
    bert_model = bert_model.to(device)
    bert_model = bert_model.eval()
    smm_record, ja, prauc, avg_p, avg_r, avg_f1 = [[] for _ in range(6)]
    med_cnt, visit_cnt = 0, 0

    if args.dataset == 'eICU':
        med_num = voc_size[1]
    else:
        med_num = voc_size[2]
    our_test_med_frequency = np.zeros(med_num)

    for step, input_seq in enumerate(data_eval):
        y_gt, y_pred, y_pred_prob, y_pred_label = [], [], [], []

        # if len(input_seq) < 5:
        #     continue

        for adm_idx, adm in enumerate(input_seq):
            # if adm_idx != 4:
            #     continue
            # all_med += len(adm[2])

            ################模型################################
            # result, _, _, _, _ = bert_model(med_text, adm[3], adm[4], adm[5])

            # todo: 不同的bert，tokenizer不同，只能分别调用
            patient_data = input_seq[:adm_idx + 1]
            seq_len = len(patient_data)

            patient_text = []
            if args.dataset == 'eICU':
                for idx, patient in enumerate(patient_data):
                    if idx == seq_len - 1:
                        patient_text.append(patient[3][0])
                    else:
                        patient_text.append(patient[3][0] + patient[3][1])
                diag_text = patient_data[-1][2]
            else:
                for idx, patient in enumerate(patient_data):
                    if idx == seq_len - 1:
                        patient_text.append(patient[5][0] + patient[5][1])
                    else:
                        patient_text.append(patient[5][0] + patient[5][1] + patient[5][2])
                diag_text, proc_text = patient_data[-1][3], patient_data[-1][4]
                proc_input = tokenizer(proc_text, return_tensors='pt', truncation=True, padding=True,
                                       max_length=512)
                proc_input = proc_input.to(device)

            # 对患者文本进行处理
            drug_input = med_text
            diag_input = tokenizer(diag_text, return_tensors='pt', truncation=True, padding=True, max_length=512)
            diag_input = diag_input.to(device)
            patient_input = tokenizer(patient_text, return_tensors='pt', truncation=True, padding=True,
                                      max_length=512)
            patient_input = patient_input.to(device)

            if args.dataset == 'eICU':
                output = bert_model(patient_data, drug_input, diag_input, patient_input)
            else:
                output = bert_model(patient_data, drug_input, diag_input, proc_input, patient_input)
            ###########################################################################

            y_gt_tmp = np.zeros(med_num)
            if args.dataset == 'eICU':
                y_gt_tmp[adm[1]] = 1
            else:
                y_gt_tmp[adm[2]] = 1
            y_gt.append(y_gt_tmp)

            output = torch.sigmoid(output).detach().cpu().numpy()[0]
            y_pred_prob.append(output)

            y_pred_tmp = output.copy()
            y_pred_tmp[y_pred_tmp >= 0.5] = 1
            y_pred_tmp[y_pred_tmp < 0.5] = 0
            y_pred.append(y_pred_tmp)

            our_test_med_frequency = our_test_med_frequency + y_pred_tmp

            y_pred_label_tmp = np.where(y_pred_tmp == 1)[0]

            y_pred_label.append(sorted(y_pred_label_tmp))
            visit_cnt += 1
            med_cnt += len(y_pred_label_tmp)
        smm_record.append(y_pred_label)
        adm_ja, adm_prauc, adm_avg_p, adm_avg_r, adm_avg_f1 = multi_label_metric(
            np.array(y_gt), np.array(y_pred), np.array(y_pred_prob)
        )
        ja.append(adm_ja)
        prauc.append(adm_prauc)
        avg_p.append(adm_avg_p)
        avg_r.append(adm_avg_r)
        avg_f1.append(adm_avg_f1)
        llprint('\rtest step: {} / {}'.format(step + 1, len(data_eval)))



    with open('our_test_med_frequency.pkl', 'wb') as picklefile:
        pickle.dump(our_test_med_frequency, picklefile)

    ddi_rate = ddi_rate_score(smm_record, path=DDI_store_path)
    output_str = '\nDDI Rate: {:.4f}, Jaccard: {:.4f}, PRAUC: {:.4f}, ' +\
        'AVG_PRC: {:.4f}, AVG_RECALL: {:.4f}, AVG_F1: {:.4f}, AVG_MED: {:.4f}\n'
    llprint(output_str.format(
        ddi_rate, np.mean(ja), np.mean(prauc), np.mean(avg_p),
        np.mean(avg_r), np.mean(avg_f1), med_cnt / visit_cnt
    ))
    return ddi_rate, np.mean(ja), np.mean(prauc), np.mean(avg_p), \
        np.mean(avg_r), np.mean(avg_f1), med_cnt / visit_cnt

def Test_bert(args, bert_model, tokenizer, model_path, device, data_test,
              med, med_text,
              voc_size, drug_data, ddi_adj, dataset_path):
    # with open(model_path, 'rb') as Fin:
    #     model.load_state_dict(torch.load(Fin, map_location=device))
    # model = model.to(device).eval()
    trainable_weights = torch.load(model_path, map_location=device)
    bert_model.load_state_dict(trainable_weights, strict=False)
    bert_model = bert_model.to(device).eval()

    DDI_store_path = '../data/' + dataset_path + '/ddi_A_final.pkl'

    print('--------------------Begin Testing--------------------')
    ddi_list, ja_list, prauc_list, f1_list, med_list = [], [], [], [], []
    # data_test = data_test.dataset
    tic, result, sample_size = time.time(), [], round(len(data_test) * 0.8)
    # tic, result, sample_size = time.time(), [], round(len(data_test) * 1)
    all_data = []
    for batch in data_test:  # 逐批次
        all_data.append(batch)
    np.random.seed(0)
    for _ in range(10):
        # test_sample = np.random.choice(data_test, sample_size, replace=True)
        # test_sample = random.choices(data_test, k=sample_size)
        # test_sample = random.choices(all_data, k=sample_size)
        test_sample = random.sample(data_test, k=sample_size)
        ddi_rate, ja, prauc, avg_p, avg_r, avg_f1, avg_med = \
            bert_eval_one_epoch(bert_model, tokenizer, med, med_text,
                                test_sample, voc_size, drug_data,
                                DDI_store_path, ddi_adj, device)
        result.append([ddi_rate, ja, avg_f1, prauc, avg_med])
    result = np.array(result)
    mean, std = result.mean(axis=0), result.std(axis=0)
    metric_list = ['ddi_rate', 'ja', 'avg_f1', 'prauc', 'med']
    outstring = ''.join([
        "{}:\t{:.4f} $\\pm$ {:.4f} & \n".format(metric_list[idx], m, s)
        for idx, (m, s) in enumerate(zip(mean, std))
    ])
    print(outstring)
    print('average test time: {}'.format((time.time() - tic) / 10))
    print('parameters', get_n_params(bert_model))

def Train_bert(
    args, bert_model, tokenizer, device, data_train, data_eval, data_test,
        med, med_text,
        voc_size, drug_data, ddi_adj, optimizer, target_ddi, dataset_path,
):
    bert_model = bert_model.to(device)
    history, best_epoch, best_ja = defaultdict(list), 0, 0
    total_train_time, ddi_losses, ddi_values = 0, [], []
    DDI_store_path = '../data/' + dataset_path + '/ddi_A_final.pkl'
    EPOCH = 20
    log_dir = '../saved/bert_model/'

    for epoch in range(EPOCH):
        print(f'----------------Bert Train Epoch {epoch}------------------')
        bert_model = bert_model.train()
        tic, ddi_losses_epoch = time.time(), []
        for step, input_seq in enumerate(data_train):

            # 每位患者的每次就诊都可以作为一次预测，一位患者的第n次就诊，用前n-1次就诊记录来预测第n次的结果，并计算损失
            # 这样应该可以充分利用数据
            for adm_idx, adm in enumerate(input_seq):
                if args.dataset == 'eICU':
                    # 创建一个数组长度voc_size[2]=131，代表131种药物
                    bce_target = torch.zeros((1, voc_size[1])).to(device)
                    bce_target[:, adm[1]] = 1

                    multi_target = -torch.ones((1, voc_size[1])).long()
                    for idx, item in enumerate(adm[1]):
                        multi_target[0][idx] = item
                    multi_target = multi_target.to(device)
                else:
                    # 创建一个数组长度voc_size[2]=131，代表131种药物
                    bce_target = torch.zeros((1, voc_size[2])).to(device)
                    bce_target[:, adm[2]] = 1

                    multi_target = -torch.ones((1, voc_size[2])).long()
                    for idx, item in enumerate(adm[2]):
                        multi_target[0][idx] = item
                    multi_target = multi_target.to(device)

                ################模型################################
                # result, _, _, _, _ = bert_model(med_text, adm[3], adm[4], adm[5])

                # todo: 不同的bert，tokenizer不同，只能分别调用
                patient_data = input_seq[:adm_idx + 1]
                seq_len = len(patient_data)

                patient_text = []
                if args.dataset == 'eICU':
                    for idx, patient in enumerate(patient_data):
                        if idx == seq_len - 1:
                            patient_text.append(patient[3][0])
                        else:
                            patient_text.append(patient[3][0] + patient[3][1])
                    diag_text = patient_data[-1][2]
                else:
                    for idx, patient in enumerate(patient_data):
                        if idx == seq_len - 1:
                            patient_text.append(patient[5][0] + patient[5][1])
                        else:
                            patient_text.append(patient[5][0] + patient[5][1] + patient[5][2])
                    diag_text, proc_text = patient_data[-1][3], patient_data[-1][4]
                    proc_input = tokenizer(proc_text, return_tensors='pt', truncation=True, padding=True,
                                           max_length=512)
                    proc_input = proc_input.to(device)

                # 对患者文本进行处理
                drug_input = med_text
                diag_input = tokenizer(diag_text, return_tensors='pt', truncation=True, padding=True, max_length=512)
                diag_input = diag_input.to(device)
                patient_input = tokenizer(patient_text, return_tensors='pt', truncation=True, padding=True,
                                          max_length=512)
                patient_input = patient_input.to(device)

                if args.dataset == 'eICU':
                    result = bert_model(patient_data, drug_input, diag_input, patient_input)
                else:
                    result = bert_model(patient_data, drug_input, diag_input, proc_input, patient_input)
                ###########################################################################

                #######################loss############################################
                neg_pred_prob = torch.sigmoid(result)
                neg_pred_prob = torch.matmul(neg_pred_prob.t(), neg_pred_prob)
                loss_ddi = 0.0005 * neg_pred_prob.mul(ddi_adj).sum()
                ########################################################################

                sigmoid_res = torch.sigmoid(result)
                loss_bce = binary_cross_entropy_with_logits(result, bce_target)
                loss_multi = multilabel_margin_loss(sigmoid_res, multi_target)

                result = sigmoid_res.detach().cpu().numpy()[0]
                # 对应论文中的Threshold
                result[result >= 0.5] = 1
                result[result < 0.5] = 0
                y_label = np.where(result == 1)[0]
                loss = 0.95 * loss_bce + 0.05 * loss_multi

                ddi_losses_epoch.append(loss_ddi.detach().cpu().item())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            llprint('\rtraining step: {} / {} loss:{:.4f} len:{}'.format(step, len(data_train), loss, len(y_label)))
        ddi_losses.append(sum(ddi_losses_epoch) / len(ddi_losses_epoch))
        print(f'\nddi_loss : {ddi_losses[-1]}\n')
        train_time, tic = time.time() - tic, time.time()
        total_train_time += train_time

        ddi_rate, ja, prauc, avg_p, avg_r, avg_f1, avg_med = \
            bert_eval_one_epoch(args, bert_model, tokenizer, med, med_text,
                                data_eval, voc_size, drug_data,
                                DDI_store_path, ddi_adj, device)
        print(f'training time: {train_time}, testing time: {time.time() - tic}')
        ddi_values.append(ddi_rate)
        history['ja'].append(ja)
        history['ddi_rate'].append(ddi_rate)
        history['avg_p'].append(avg_p)
        history['avg_r'].append(avg_r)
        history['avg_f1'].append(avg_f1)
        history['prauc'].append(prauc)
        history['med'].append(avg_med)


        print('ddi: {}, Med: {}, Ja: {}, F1: {}, PRAUC: {}'.format(
                np.mean(history['ddi_rate'][-5:]),
                np.mean(history['med'][-5:]),
                np.mean(history['ja'][-5:]),
                np.mean(history['avg_f1'][-5:]),
                np.mean(history['prauc'][-5:])
            ))
        model_name = 'Epoch_{}_TARGET_{:.2f}_JA_{:.4f}_DDI_{:.4f}.pth'.format(
            epoch, target_ddi, ja, ddi_rate
        )
        if ja >= best_ja:
            torch.save(bert_model.get_trainable_state_dict(), os.path.join(log_dir, model_name))
        if epoch != 0 and best_ja <= ja:
            best_epoch = epoch
            best_ja = ja
        print('best_epoch: {}'.format(best_epoch))
