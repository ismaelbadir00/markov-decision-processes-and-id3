import pathlib

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from numpy.random import RandomState
from sklearn.model_selection import KFold

"""
========================================================================
========================================================================
                Utility and Auxiliary functions
========================================================================
========================================================================
"""

ID1 = 323084830  # TODO: change it to your personal ID
ID2 = 318538162 # TODO: change it to your personal ID


ID_KEY = ID1+ID2%1000000000
random_gen = RandomState(seed=ID_KEY)
print_formatted_values = False


def set_formatted_values(value=True):
    global print_formatted_values
    print_formatted_values = value


def accuracy(y: np.array, y_pred: np.array):
    """
    Calculate prediction accuracy: the fraction of predictions in that are
    equal to the ground truth.
    :param y: Ground truth tensor of shape (N,)
    :param y_pred: Predictions vector of shape (N,)
    :return: The prediction accuracy as a fraction.
    """
    # TODO: Calculate prediction accuracy. Don't use an explicit loop.

    assert y.shape == y_pred.shape
    assert y.ndim == 1 #Both y and y_pred are one-dimensional arrays.

    # ====== YOUR CODE: ======
    accuracy_val =  np.mean(y_pred == y)
    # ========================

    return accuracy_val


def rm_row(n, top=330):
    ret = []
    ind = [n for n in range(0,top,10)]
    tmp = n
    for inde in ind:
        dig = n % 10
        ret.append(inde + dig)  
        n = n//10 if n > 10 else tmp
    return ret


def load_data_set(clf_type: str):
    """
    Uses pandas to load train and test dataset.
    :param clf_type: a string equals 'ID3'
    :return: A tuple of (attributes_names, train_dataset, test_dataset).
    """
    assert clf_type == 'ID3', "The parameter clf_type must be 'ID3'"
    # Build the path to the folder that holds train.csv / test.csv
    base_path = pathlib.Path(__file__).parent.resolve()
    dataset_dir = base_path / f"{clf_type}-dataset"
    train_file = dataset_dir / "train.csv"
    test_file  = dataset_dir / "test.csv"

    # Now load with pandas
    train_dataset = pd.read_csv(train_file)
    test_dataset  = pd.read_csv(test_file)

    # If you don’t really need rm_row, you can drop those lines; otherwise
    # re-enable them here, after verifying the logic:
    # train_dataset = train_dataset.drop(rm_row(ID_KEY), axis=0).reset_index(drop=True)
    # test_dataset  = test_dataset.drop(rm_row(ID_KEY, 100), axis=0).reset_index(drop=True)

    attributes_names = list(train_dataset.columns)
    return attributes_names, train_dataset, test_dataset


def create_train_validation_split(dataset: np.array, kf: KFold, validation_ratio: float = 0.2):
    """
    Splits a dataset into a train and validation set, returning a
    DataLoader for each.

    ----------------
    usage:

    ds_train, ds_valid = next(folds)
    x_train, y_train, x_valid, y_valid = get_dataset_split(ds_train, ds_valid, target_attribute)
    ----------------

    :param kf: KFold instance
    :param dataset: The dataset to split.
    :param validation_ratio: Ratio (in range 0,1) of the validation set size to
        total dataset size.
    :return: A tuple of train and validation datasets split, as generator.
    """
    if not (0.0 < validation_ratio < 1.0):
        raise ValueError(validation_ratio)

    #  Create two data loader instances, dl_train and dl_valid.
    #  They should together represent a train/validation split of the given
    #  dataset. Make sure that:
    #  1. Validation set size is validation_ratio * total number of samples.
    #  2. No sample is in both datasets. You can select samples at random
    #     from the dataset.

    for train_index, val_idx in kf.split(dataset):
        dl_train = dataset.loc[train_index]
        dl_valid = dataset.loc[val_idx]
        yield dl_train, dl_valid
    # ========================


def util_plot_graph(x, y, x_label, y_label, num_folds=5):
    """
    Auxiliary function for k-fold Cross-validation experiments
    """
    _, ax = plt.subplots(figsize=(12, 6), subplot_kw=dict(xticks=x))
    x_label = f'{x_label}'
    y_label = f'{y_label}'
    title_font = {'family': 'serif',
                  'weight': 'normal',
                  'size': 16,
                  }
    axis_font = {'family': 'serif',
                 'weight': 'normal',
                 'size': 14,
                 }

    plt.plot(x, y, 'r-d')  # plotting t, a separately
    ax.set_title(f'{num_folds}-fold Cross-validation', fontdict=title_font)
    plt.xlabel(x_label, fontdict=axis_font)
    plt.ylabel(y_label, fontdict=axis_font)
    plt.grid(True)
    plt.show()


def get_dataset_split(train_set: np.array, test_set: np.array, target_attribute: str):
    """
    Splits a dataset into a sample and label set, returning a tuple for each.
    :param train_set: train set
    :param test_set: test set
    :param target_attribute: attribute for classifying, the label column
    :return: A tuple of train and test datasets split.
    """
    x_train = np.array(train_set.drop(target_attribute, axis=1).copy())
    y_train = np.array(train_set[target_attribute].copy())

    x_test = np.array(test_set.drop(target_attribute, axis=1).copy())
    y_test = np.array(test_set[target_attribute].copy())

    return x_train, y_train, x_test, y_test
