from abc import ABC, abstractmethod
from typing import List, Tuple

from typing import Dict
import torch
import torch.nn as nn
from baselines.DiffusionPolicy.diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin
from baselines.DiffusionPolicy.diffusion_policy.model.common.normalizer import LinearNormalizer

class BaseImagePolicy(ModuleAttrMixin):
    # init accepts keyword argument shape_meta, see config/task/*_image.yaml

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict:
            str: B,To,*
        return: B,Ta,Da
        """
        raise NotImplementedError()

    # reset state for stateful policies
    def reset(self):
        pass

    # ========== training ===========
    # no standard training interface except setting normalizer
    def set_normalizer(self, normalizer: LinearNormalizer):
        raise NotImplementedError()
    

class BasePolicy(ABC):

    """
    A base policy
    """

    def __init__(self) -> None:
        ...


    def train(self):
        """
        Train the policy
        """
        raise NotImplementedError


    @abstractmethod
    def evaluate(self, num_eps: int, model_eps: str ='latest') -> Tuple[List[float], List[float], List[float], str]:
        """
        Implement this function to evaluate the policy for `num_epochs`
        :param num_eps: total number of episodes to evaluate
        :param model_eps: the specific model checkpoint. Provide an integer step number as a string
        :return: a tuple of four elements, 1. efficiency score list, 2. effort score list, 3. reward list, 4. algorithm name
        """
        raise NotImplementedError


    @abstractmethod
    def act(self, observation, **kwargs):
        """
        Implement this function to compute an action given the observation
        """
        raise NotImplementedError
