"""Classical baselines: popularity, item-based CF, biased matrix factorisation."""

from recsys.models.baselines.base import Baseline
from recsys.models.baselines.biased_mf import BiasedMF
from recsys.models.baselines.item_cf import ItemCF
from recsys.models.baselines.popularity import GlobalItemPopularity, RandomBaseline

__all__ = ["Baseline", "BiasedMF", "ItemCF", "GlobalItemPopularity", "RandomBaseline"]
