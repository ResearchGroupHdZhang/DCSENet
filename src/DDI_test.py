import dill
import sys
from data_loader import mimic_data
sys.path.append("..")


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

def med_len(data):
    split_point = int(len(data) * 2 / 3)
    data_train = data[:split_point]
    eval_len = int(len(data[split_point:]) / 2)
    data_test = data[split_point:split_point + eval_len]
    data_eval = data[split_point + eval_len:]

    train_dataset = mimic_data(data_train)
    eval_dataset = mimic_data(data_eval)
    test_dataset = mimic_data(data_test)

    sum = 0
    counts = 0
    test_iterator = iter(test_dataset)
    count = 0
    med_len = 0
    for data in test_iterator:
        count += 1
        med_len = med_len + len(data[0][2])
    test_med_len = (1.0 * med_len) / count
    sum += med_len
    counts += count

    eval_iterator = iter(eval_dataset)
    count = 0
    med_len = 0
    for data in eval_iterator:
        count += 1
        med_len = med_len + len(data[0][2])
    eval_med_len = (1.0 * med_len) / count
    sum += med_len
    counts += count

    train_iterator = iter(train_dataset)
    count = 0
    med_len = 0
    for data in train_iterator:
        count += 1
        med_len = med_len + len(data[0][2])
    train_med_len = (1.0 * med_len) / count
    sum += med_len
    counts += count

    aver_len = (1.0 * sum) / counts

    return train_med_len, eval_med_len, test_med_len, aver_len

if __name__ == '__main__':
    # load data
    data_path = '../data/records_final.pkl'
    ddi_A_path = '../data/ddi_A_final.pkl'
    data = dill.load(open(data_path, 'rb'))
    ddi_A = dill.load(open(ddi_A_path, 'rb'))
    # 数据本身ddi
    ddi = dataset_ddi(data, ddi_A)
    # 数据药物平均长度
    train_med_len, eval_me_len, test_med_len, aver_med_len = med_len(data)

    print('train:{:.4}, eval:{:.4}, test:{:.4}, aver:{:.4}'
          .format(train_med_len, eval_me_len, test_med_len, aver_med_len))
    print('Dataset DDI rate：{}'.format(ddi))