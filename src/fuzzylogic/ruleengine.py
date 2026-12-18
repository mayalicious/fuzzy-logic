from abc import ABC, abstractmethod

import torch
from torch import nn
from matplotlib import pyplot as plt

from ._expressionengine import _Expression
from .structs import LinguisticVariable, Rule, _FuzzySet, _MamdaniRule, _TSKRule, Universe


def _collect_fuzzy_sets(node, found: dict):
    if isinstance(node, _FuzzySet):
        found[id(node)] = node
    elif isinstance(node, _Expression):
        _collect_fuzzy_sets(node.a, found)
        _collect_fuzzy_sets(node.b, found)


class RuleEngine(nn.Module, ABC):
    def __init__(self, *universes: Universe):
        super().__init__()
        self.rules: list[Rule] = []
        self.activations: dict = {}
        self.crisp: float | None = None
        self.universes: dict[str, Universe] = {universe.name: universe for universe in universes}

    def add_rule(self, rule: Rule):
        self.rules.append(rule)

    def forward(self, x: LinguisticVariable) -> torch.Tensor:
        return self.infer(x)

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        """Yield the parameters of all membership functions used by the engine.

        Membership functions can be reassigned on a universe at any time, so they are
        looked up on every call instead of being registered as submodules.
        """
        fuzzy_sets = {}
        for universe in self.universes.values():
            for fuzzy_set in universe._sets.values():
                fuzzy_sets[id(fuzzy_set)] = fuzzy_set
        for rule in self.rules:
            _collect_fuzzy_sets(rule.p, fuzzy_sets)
            _collect_fuzzy_sets(rule.q, fuzzy_sets)

        seen = set()
        for fuzzy_set in fuzzy_sets.values():
            if not isinstance(fuzzy_set.func, nn.Module):
                continue
            for name, param in fuzzy_set.func.named_parameters():
                if id(param) not in seen:
                    seen.add(id(param))
                    yield f'{prefix}{fuzzy_set}.{name}', param

    @abstractmethod
    def infer(self, x: LinguisticVariable) -> torch.Tensor:
        pass

    @abstractmethod
    def _defuzz(self, *args):
        pass

    @abstractmethod
    def _compute_activations(self, x: LinguisticVariable):
        pass


class MamdaniRuleEngine(RuleEngine):
    def __init__(self, *universes: Universe):
        super().__init__(*universes)
        self.agg: torch.Tensor | None = None
        self._target: Universe | None = None

    def _defuzz(self):
        domain = torch.as_tensor(self.rules[0].q.universe.domain, dtype=torch.float64)
        self.crisp = torch.sum(self.agg * domain, dim=-1) / (torch.sum(self.agg, dim=-1) + 1e-9)

    def __aggregate(self):
        self.agg = torch.stack(list(self.activations.values())).amax(dim=0)

    def _compute_activations(self, x: LinguisticVariable):
        self.activations = {rule: rule(x) for rule in self.rules}

    def add_rule(self, rule):
        # Validate rule
        target = rule.target
        if self._target is None:
            self._target = target
        elif self._target != target:
            raise ValueError(f'Rule target universe {target.name} does not match existing target universe {self._target.name}. All rules must have the same target universe.')

        super().add_rule(rule)

    def infer(self, x: LinguisticVariable) -> torch.Tensor:
        # Run rules
        self._compute_activations(x)

        # Aggregate rules
        self.__aggregate()

        # Defuzzify
        self._defuzz()

        return self.crisp

    def plot(self):
        if self._target is None:
            raise ValueError('No target universe defined. Add rules before plotting.')

        agg = self.agg.detach().numpy()
        crisp = float(self.crisp.detach())
        plt.figure()
        plt.fill_between(self._target._domain, agg, alpha=0.5, label='aggregation')
        plt.plot(self._target._domain, agg)
        plt.axvline(crisp, linestyle='--', label=f'crisp output')
        plt.text(crisp+crisp*0.01, self._target._domain[0], f'{crisp:.2f}', horizontalalignment='left', verticalalignment='bottom', color='tab:blue', fontweight='bold')
        plt.xlabel(self._target.name)
        plt.ylabel(f'{r"$\mu$"}({self._target.name})')
        plt.ylim(-0.1, 1.1)
        plt.grid()
        plt.legend()
        plt.show()


class TSKRuleEngine(RuleEngine):
    def __init__(self, *universes: Universe):
        super().__init__(*universes)

    def infer(self, x: LinguisticVariable) -> torch.Tensor:
        self._compute_activations(x)
        self._defuzz(x)
        return self.crisp

    def _defuzz(self, x: LinguisticVariable):
        num = sum(activation * rule.q(x) for rule, activation in self.activations.items())
        den = sum(self.activations.values())
        self.crisp = num / den

    def _compute_activations(self, x: LinguisticVariable):
        self.activations = {rule: rule.p(x) for rule in self.rules}
