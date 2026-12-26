"""Evaluate the trained classifier on the held-out companies."""

import os

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import config
from reporting import load_predictions


def main_evaluate():
    _, labels, probabilities = load_predictions()
    predicted = (probabilities >= config.DECISION_THRESHOLD).astype(int)
    print(f"Held-out reports {len(labels)}, threshold {config.DECISION_THRESHOLD}")
    print(classification_report(labels, predicted, labels=[0, 1],
                                target_names=['Non-Default', 'Default'], zero_division=0))
    cm = confusion_matrix(labels, predicted, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(8, 6))
    names = ['Non-Default', 'Default']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=names, yticklabels=names)
    ax.set(title=f'Held-out reports (n={len(labels)}, threshold={config.DECISION_THRESHOLD})',
           xlabel='Predicted label', ylabel='True label')
    fig.tight_layout()
    fig.savefig(os.path.join(config.IMAGES_DIR, 'confusion_matrix.png'))
    plt.close(fig)


if __name__ == '__main__':
    main_evaluate()
