"""External disease–gene priors and expression-only diagnostic prediction."""

from .model import DiseaseGenePriorPretrainer, DiseasePriorClassifier, FrozenDiseaseGenePrior

__all__ = ['DiseaseGenePriorPretrainer', 'DiseasePriorClassifier', 'FrozenDiseaseGenePrior']
