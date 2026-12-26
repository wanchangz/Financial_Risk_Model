"""Plot training feature importance and the held-out precision-recall curve."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

import config
from reporting import load_predictions


def plot_feature_importance(model, save_path):
    importance = pd.Series(model.feature_importances_, index=model.feature_names_in_)
    top = importance[importance > 0].nlargest(20)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(top) + 1.5)))
    bars = ax.barh(top.index, top.values, color='cornflowerblue')
    ax.bar_label(bars, fmt='%.3f', padding=4)
    ax.margins(x=0.12)
    ax.invert_yaxis()
    title = 'Top 20 features' if (importance > 0).sum() > 20 else 'Features with nonzero importance'
    ax.set(title=f'{title} in the training sample', xlabel='Relative importance')
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def threshold_index(precision, target=0.60):
    # The last point has recall zero and no corresponding decision threshold.
    candidates = np.flatnonzero(precision[:-1] >= target)
    return int(candidates[0]) if candidates.size else None


def plot_pr_curve(true_labels, probabilities, save_path):
    precision, recall, thresholds = precision_recall_curve(true_labels, probabilities)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(recall, precision, color='dodgerblue', lw=2,
            label=f'PR curve (trapezoidal area {auc(recall, precision):.2f})')
    idx = threshold_index(precision)
    if idx is not None:
        ax.plot(recall[idx], precision[idx], 'ro', label=f'Example threshold {thresholds[idx]:.3f}')
    ax.set(xlabel='Recall', ylabel='Precision', ylim=(0, 1.05),
           title=f'Precision and recall on held-out reports (n={len(true_labels)})')
    ax.grid(alpha=0.3)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main():
    model, labels, probabilities = load_predictions()
    plot_feature_importance(model, os.path.join(config.IMAGES_DIR, 'feature_importance.png'))
    plot_pr_curve(labels, probabilities, os.path.join(config.IMAGES_DIR, 'precision_recall_curve.png'))
    print(f"Saved plots for {len(labels)} held-out reports to {config.IMAGES_DIR}")


if __name__ == '__main__':
    main()
