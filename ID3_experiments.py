from ID3 import ID3
from utils import load_data_set, get_dataset_split, create_train_validation_split, util_plot_graph, accuracy
import numpy as np
from sklearn.model_selection import KFold

# ============================================================================
#                              Experiments
# ============================================================================

target_attribute = 'diagnosis'

def find_best_pruning_m(train_dataset, m_choices, num_folds=5):
    """
    Use cross validation to find the best M for the ID3 model.
    :param train_dataset: np.array or pandas DataFrame for training data
    :param m_choices: list of M values to try
    :param num_folds: number of CV folds
    :return: (best_M, accuracies) where accuracies[i] are fold accuracies for m_choices[i]
    """
    accuracies = []
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=123456789)
    for m in m_choices:
        fold_acc = []
        for train_idx, val_idx in kf.split(train_dataset):
            train_split = train_dataset.iloc[train_idx]
            valid_split = train_dataset.iloc[val_idx]
            x_tr, y_tr, x_val, y_val = get_dataset_split(train_split, valid_split, target_attribute)
            model = ID3(label_names=attributes_names, min_for_pruning=m)
            model.fit(x_tr, y_tr)
            preds = model.predict(x_val)
            fold_acc.append(accuracy(y_val, preds))
        accuracies.append(fold_acc)
    means = np.array([np.mean(fa) for fa in accuracies])
    best_M = m_choices[int(np.argmax(means))]
    return best_M, accuracies

def basic_experiment(x_train, y_train, x_test, y_test, formatted_print=False):
    """
    Train full ID3 tree and evaluate on test set.
    """
    model = ID3(label_names=attributes_names)
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    acc = accuracy(y_test, preds)
    assert acc > 0.9, "Full ID3 should achieve >=90% accuracy"
    if formatted_print:
        print(f'Full ID3 Test Accuracy: {acc*100:.2f}%')
    return acc

def cross_validation_experiment(plot_graph=True):
    """
    Perform CV to choose best M, plot and print results.
    """
    attributes_names, train_dataset, _ = load_data_set('ID3')
    m_choices = [0, 5, 10, 20, 50]
    assert len(m_choices) >= 5, "Define at least 5 M values"
    best_m, accuracies = find_best_pruning_m(train_dataset, m_choices, num_folds=5)
    acc_means = [np.mean(fa)*100 for fa in accuracies]
    if plot_graph:
        util_plot_graph(x=m_choices, y=acc_means, x_label='M', y_label='CV Accuracy (%)')
        print(f"{'M':>5} | {'CV Acc (%)':>10}")
        print('-'*20)
        for m, mean_acc in zip(m_choices, acc_means):
            print(f"{m:>5} | {mean_acc:>10.2f}")
        print('-'*20)
        print(f"Best M: {best_m} with CV Acc {acc_means[m_choices.index(best_m)]:.2f}%")
    return best_m

def best_m_test(x_train, y_train, x_test, y_test, min_for_pruning):
    """
    Train pruned ID3 with best M and evaluate on test set.
    """
    model = ID3(label_names=attributes_names, min_for_pruning=min_for_pruning)
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    acc = accuracy(y_test, preds)
    print(f"Pruned ID3 Test Accuracy: {acc*100:.2f}%")
    return acc

if __name__ == '__main__':
    attributes_names, train_dataset, test_dataset = load_data_set('ID3')
    x_train, y_train, x_test, y_test = get_dataset_split(train_dataset, test_dataset, target_attribute)
    basic_experiment(x_train, y_train, x_test, y_test, formatted_print=True)
    best_m = cross_validation_experiment(plot_graph=True)
    best_m_test(x_train, y_train, x_test, y_test, min_for_pruning=best_m)
