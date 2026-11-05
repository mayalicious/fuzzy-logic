import unittest
import numpy as np

from fuzzylogic import operators
from fuzzylogic.config import Config
from fuzzylogic.memfunc import trimf
from fuzzylogic.ruleengine import MamdaniRuleEngine
from fuzzylogic.structs import Universe, Rule, LinguisticVariable


class _TestDynamicMFAssignment(unittest.TestCase):

    def setUp(self):
        """Set up test fixtures before each test method."""
        # Set configuration for t-norm and t-conorm
        Config.tnorm = operators.TNorm.minimum
        Config.tconorm = operators.TConorm.maximum

    def test_dynamic_mf_assignment(self):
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

        # Plot the initial membership functions
        quality.plot()
        service.plot()
        tip.plot()

        # Define rules
        rule_1 = Rule(quality.low & service.low | service.medium, tip.low)
        rule_2 = Rule(service.medium, tip.medium)
        rule_3 = Rule(quality.high | service.high, tip.high)

        # Add rules to engine
        fis.add_rule(rule_1)
        fis.add_rule(rule_2)
        fis.add_rule(rule_3)

        # Perform the first inference
        lvar_a = LinguisticVariable(quality=6.5, service=9.8)
        result_a = fis.infer(lvar_a)

        # Dynamically change membership functions
        fis.universes['quality'].low = trimf((0, 0, 2.5))
        fis.universes['quality'].medium = trimf((0, 2.5, 5))
        fis.universes['quality'].high = trimf((2.5, 5, 5))
        fis.universes['service'].low = trimf((5, 5, 7.5))
        fis.universes['service'].medium = trimf((5, 7.5, 10))
        fis.universes['service'].high = trimf((7.5, 10, 10))
        fis.universes['tip'].low = trimf((6.5, 6.5, 13))
        fis.universes['tip'].medium = trimf((6.5, 13, 19.5))
        fis.universes['tip'].high = trimf((13, 19.5, 19.5))

        # Plot the altered membership functions
        fis.universes['quality'].plot()
        fis.universes['service'].plot()
        fis.universes['tip'].plot()

        # Perform the second inference
        lvar_b = LinguisticVariable(quality=6.5, service=9.8)
        result_b = fis.infer(lvar_b)

        assert result_a != result_b, "The results should differ after changing the membership functions."


def create_test_suite():
    """Create a test suite with all test cases."""
    suite = unittest.TestSuite()
    suite.addTest(unittest.makeSuite(_TestDynamicMFAssignment))
    return suite


if __name__ == '__main__':
    # Run all tests
    unittest.main(verbosity=2)