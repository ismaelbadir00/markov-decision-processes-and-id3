# ID3.py
import math
import numpy as np
from DecisonTree import Leaf, Question, DecisionNode

class ID3:
    def __init__(self, label_names: list, min_for_pruning=0, target_attribute='diagnosis'):
        self.label_names = label_names
        self.target_attribute = target_attribute
        self.tree_root = None
        self.min_for_pruning = min_for_pruning

    @staticmethod
    def entropy(_rows, labels: np.ndarray) -> float:
        """
        Compute entropy purely from labels; _rows is ignored to avoid None issues.
        """
        # Count label frequencies
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        total = len(labels)
        ent = 0.0
        for count in counts.values():
            p = count / total
            ent -= p * math.log2(p) if p > 0 else 0.0
        return ent

    def info_gain(self, left, left_labels, right, right_labels, current_uncertainty=None) -> float:
        n_left = len(left_labels)
        n_right = len(right_labels)
        n = n_left + n_right
        if current_uncertainty is None:
            # Only labels matter for entropy
            current_uncertainty = ID3.entropy(None, np.concatenate([left_labels, right_labels]))
        # Child entropies
        e_left = ID3.entropy(None, left_labels)
        e_right = ID3.entropy(None, right_labels)
        return current_uncertainty - (n_left/n)*e_left - (n_right/n)*e_right

    def partition(self, rows, labels, question: Question, current_uncertainty) -> tuple:
        true_rows, true_labels, false_rows, false_labels = [], [], [], []
        for x, y in zip(rows, labels):
            if question.match(x):
                true_rows.append(x); true_labels.append(y)
            else:
                false_rows.append(x); false_labels.append(y)
        tr = np.array(true_rows); fl = np.array(false_rows)
        tl = np.array(true_labels); fr = np.array(false_labels)
        gain = self.info_gain(tr, tl, fl, fr, current_uncertainty)
        return gain, tr, tl, fl, fr

    def find_best_split(self, rows, labels) -> tuple:
        best_gain = -math.inf
        best_question = None
        best_tr = best_tl = best_fr = best_fl = None
        current_uncertainty = ID3.entropy(rows, labels)
        n_features = rows.shape[1]
        for col in range(n_features):
            values = sorted(set(rows[:, col]))
            thresholds = [(values[i] + values[i+1]) / 2 for i in range(len(values)-1)]
            for v in thresholds:
                q = Question(self.label_names[col], col, v)
                gain, tr, tl, fr, fl = self.partition(rows, labels, q, current_uncertainty)
                # Tie-break on feature index
                if (gain > best_gain) or (gain == best_gain and (best_question is None or col > best_question.column_idx)):
                    best_gain, best_question = gain, q
                    best_tr, best_tl, best_fr, best_fl = tr, tl, fr, fl
        return best_gain, best_question, best_tr, best_tl, best_fr, best_fl

    def build_tree(self, rows, labels):
        # If pure or too few samples, make a leaf
        # counts via entropy helper
        if len(set(labels)) == 1 or len(rows) <= self.min_for_pruning:
            return Leaf(rows, labels)
        gain, question, tr, tl, fr, fl = self.find_best_split(rows, labels)
        if gain <= 0:
            return Leaf(rows, labels)
        # Recurse
        true_branch = self.build_tree(tr, tl)
        false_branch = self.build_tree(fr, fl)
        return DecisionNode(question, true_branch, false_branch)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray):
        self.tree_root = self.build_tree(x_train, y_train)
        return self

    def predict_sample(self, row, node=None):
        if node is None:
            node = self.tree_root
        if isinstance(node, Leaf):
            return max(node.predictions, key=node.predictions.get)
        if node.question.match(row):
            return self.predict_sample(row, node.true_branch)
        return self.predict_sample(row, node.false_branch)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        return np.array([self.predict_sample(r) for r in rows])