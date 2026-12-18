import unittest
import numpy as np
import torch

from torch.nn import MSELoss
from torch.optim import Adam

from fuzzylogic import operators
from fuzzylogic.config import Config
from fuzzylogic.memfunc import trimf
from fuzzylogic.ruleengine import MamdaniRuleEngine, TSKRuleEngine
from fuzzylogic.structs import Universe, Rule, LinguisticVariable



class _TestMamdaniGradientComputation(unittest.TestCase):

    def setUp(self):
        """Set up test fixtures before each test method."""
        # Set configuration for t-norm and t-conorm
        Config.tnorm = operators.TNorm.minimum
        Config.tconorm = operators.TConorm.maximum

    def test_gradient_computation(self):
        # Define universes
        quality = Universe('quality', np.arange(0, 11, .5))
        service = Universe('service', np.arange(0, 11, .5))
        tip = Universe('tip', np.arange(0, 26, .5))

        # Create rule engine
        fis = MamdaniRuleEngine(quality, service, tip)

        # Define membership functions
        quality.low = trimf((0, 0, 5))
        quality.medium = trimf((0, 5, 10))
        quality.high = trimf((5, 10, 10))
        service.low = trimf((0, 0, 5))
        service.medium = trimf((0, 5, 10))
        service.high = trimf((5, 10, 10))
        tip.low = trimf((0, 0, 13))
        tip.medium = trimf((0, 13, 25))
        tip.high = trimf((13, 25, 25))

        # Define rules
        rule_1 = Rule(quality.low & service.low | service.medium, tip.low)
        rule_2 = Rule(service.medium, tip.medium)
        rule_3 = Rule(quality.high | service.high, tip.high)

        # Add rules to engine
        fis.add_rule(rule_1)
        fis.add_rule(rule_2)
        fis.add_rule(rule_3)

        # Torch loss and optimizer
        loss_fn = MSELoss()
        optimizer = Adam(fis.parameters(), lr=0.05)
        params = list(fis.parameters())
        self.assertGreater(len(params), 0)
        before = [p.detach().clone() for p in params]

        lvar = LinguisticVariable(quality=6.5, service=9.8)
        target_result = torch.tensor(17.5, dtype=torch.float64)

        losses = {
            'target': [],
            'partition': []
        }
        for _ in range(30):
            optimizer.zero_grad()
            loss_target = loss_fn(fis.infer(lvar), target_result)
            loss_partition = sum([uni.get_partition_error(operators.PartitionError.mse) for uni in fis.universes.values()])
            loss = loss_target + loss_partition
            loss.backward()
            optimizer.step()
            losses['target'].append(loss_target.item())
            losses['partition'].append(loss_partition.item())

        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in params))
        self.assertTrue(any(not torch.equal(b, p) for b, p in zip(before, params)))
        self.assertLess(losses['target'][-1], losses['target'][0])

    def test_batch_inference(self):
        quality = Universe('quality', np.arange(0, 11, .5))
        tip = Universe('tip', np.arange(0, 26, .5))
        quality.low = trimf((0, 0, 5))
        quality.high = trimf((5, 10, 10))
        tip.low = trimf((0, 0, 13))
        tip.high = trimf((13, 25, 25))

        fis = MamdaniRuleEngine(quality, tip)
        fis.add_rule(Rule(quality.low, tip.low))
        fis.add_rule(Rule(quality.high, tip.high))

        q = np.array([1.0, 6.5, 9.0])
        batch = fis(LinguisticVariable(quality=q))
        self.assertEqual(batch.shape, (3,))
        for i, v in enumerate(q):
            single = fis.infer(LinguisticVariable(quality=float(v)))
            self.assertAlmostEqual(batch[i].item(), single.item(), places=6)


class _TestTSKGradientComputation(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures before each test method."""
        # Set configuration for t-norm and t-conorm
        Config.tnorm = operators.TNorm.minimum
        Config.tconorm = operators.TConorm.maximum

    def test_gradient_computation(self):
        # Define universes
        quality = Universe('quality', np.arange(0, 11, 1))
        service = Universe('service', np.arange(0, 11, 1))

        # Define membership functions
        quality.low = trimf((0, 0, 5))
        quality.medium = trimf((0, 5, 10))
        quality.high = trimf((5, 10, 10))
        service.low = trimf((0, 0, 5))
        service.medium = trimf((0, 5, 10))
        service.high = trimf((5, 10, 10))

        # Define rules
        rule_1 = Rule(quality.low & service.low, quality * 0.5)
        rule_2 = Rule(service.medium, service)
        rule_3 = Rule(quality.high | service.high, (2 * service + 3 * service + 5) / 5)

        # Create rule engine
        fis = TSKRuleEngine(quality, service)

        # Torch loss and optimizer
        loss_fn = MSELoss()
        optimizer = Adam(fis.parameters(), lr=0.1)
        params = list(fis.parameters())
        self.assertGreater(len(params), 0)
        before = [p.detach().clone() for p in params]

        # Add rules to engine
        fis.add_rule(rule_1)
        fis.add_rule(rule_2)
        fis.add_rule(rule_3)

        # Test inference with the original demo values
        lvar = LinguisticVariable(quality=6.5, service=9.8)
        target_result = torch.tensor(8, dtype=torch.float64)

        losses = {
            'target': [],
            'partition': []
        }
        for _ in range(200):
            optimizer.zero_grad()
            loss_target = loss_fn(fis.infer(lvar), target_result)
            loss_partition = sum([uni.get_partition_error(operators.PartitionError.mse) for uni in fis.universes.values()])
            loss = loss_target + 0.1*loss_partition
            loss.backward()
            optimizer.step()
            losses['target'].append(loss_target.item())
            losses['partition'].append(loss_partition.item())

        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in params))
        self.assertTrue(any(not torch.equal(b, p) for b, p in zip(before, params)))
        self.assertLess(losses['target'][-1], losses['target'][0])



def create_test_suite():
    """Create a test suite with all test cases."""
    suite = unittest.TestSuite()
    suite.addTest(unittest.makeSuite(_TestMamdaniGradientComputation))
    return suite


if __name__ == '__main__':
    # Run all tests
    unittest.main(verbosity=2)