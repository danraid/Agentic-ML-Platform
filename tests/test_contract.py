import unittest
from ml_contract import Job
class TestContract(unittest.TestCase):
 def test_valid(self):self.assertEqual(Job("regression","synthetic-1","y","mae","random").seed,42)
 def test_invalid(self):
  with self.assertRaises(ValueError):Job("forecasting","data","y","mae","random")
  with self.assertRaises(ValueError):Job("classification","data","y","rmse","random")
