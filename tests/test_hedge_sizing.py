import unittest

from src.hedge.sizing import contracts_for_target_allocation, contracts_to_cover, size_put_hedge


class TestContractsForTargetAllocation(unittest.TestCase):
    def test_basic_floor_division(self):
        # $10,000 target / (100 shares/contract * $5.20 premium) = 19.23 -> 19
        contracts = contracts_for_target_allocation(target_dollar_allocation=10_000, premium=5.20)
        self.assertEqual(contracts, 19)

    def test_exact_division_no_rounding_needed(self):
        contracts = contracts_for_target_allocation(target_dollar_allocation=5_000, premium=5.00)
        self.assertEqual(contracts, 10)

    def test_target_smaller_than_one_contract_yields_zero_not_none(self):
        # Legitimate sizing outcome, not an error — should be distinguishable from None.
        contracts = contracts_for_target_allocation(target_dollar_allocation=50, premium=5.00)
        self.assertEqual(contracts, 0)
        self.assertIsNotNone(contracts)

    def test_missing_premium_returns_none_not_zero(self):
        self.assertIsNone(contracts_for_target_allocation(target_dollar_allocation=10_000, premium=None))
        self.assertIsNone(contracts_for_target_allocation(target_dollar_allocation=10_000, premium=0))
        self.assertIsNone(contracts_for_target_allocation(target_dollar_allocation=10_000, premium=-1))

    def test_negative_target_allocation_returns_none(self):
        self.assertIsNone(contracts_for_target_allocation(target_dollar_allocation=-100, premium=5.0))

    def test_custom_contract_multiplier_respected(self):
        contracts = contracts_for_target_allocation(
            target_dollar_allocation=10_000, premium=5.20, contract_multiplier=10,
        )
        self.assertEqual(contracts, 192)  # 10_000 / (10 * 5.20) = 192.3 -> 192


class TestContractsToCover(unittest.TestCase):
    def test_rounds_down_so_the_stock_is_never_over_covered(self):
        # $900,000 / (100 shares * $751.83) = 11.97 -> 11
        self.assertEqual(contracts_to_cover(900_000, 751.83), 11)

    def test_no_stock_needs_no_puts(self):
        self.assertEqual(contracts_to_cover(0, 751.83), 0)

    def test_unusable_inputs_return_none_not_zero(self):
        self.assertIsNone(contracts_to_cover(900_000, 0))
        self.assertIsNone(contracts_to_cover(900_000, None))
        self.assertIsNone(contracts_to_cover(None, 751.83))
        self.assertIsNone(contracts_to_cover(-1, 751.83))


class TestSizePutHedge(unittest.TestCase):
    def test_cover_limit_binds_when_the_budget_is_large(self):
        self.assertEqual(size_put_hedge(100_000, 6.36, 900_000, 751.83), 11)

    def test_budget_limit_binds_when_puts_are_expensive(self):
        # $5,000 / (100 * $20) = 2, fewer than the 11 that would cover the stock
        self.assertEqual(size_put_hedge(5_000, 20.0, 900_000, 751.83), 2)

    def test_either_limit_missing_returns_none(self):
        self.assertIsNone(size_put_hedge(100_000, None, 900_000, 751.83))
        self.assertIsNone(size_put_hedge(100_000, 6.36, 900_000, None))


if __name__ == "__main__":
    unittest.main()
