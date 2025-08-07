"""
Basic tests for the Pharmacy LLM Agent
"""

import unittest
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from knowledge_base_simulator import KnowledgeBaseSimulator
from pharmacy_tools import PharmacyTools


class TestKnowledgeBaseSimulator(unittest.TestCase):
    """Test the knowledge base simulator."""
    
    def setUp(self):
        self.kb = KnowledgeBaseSimulator()
    
    def test_get_drug_info(self):
        """Test drug information retrieval."""
        # Test existing drug
        result = self.kb.get_drug_info("Metformin")
        self.assertIn("Metformin", result)
        self.assertIn("side effects", result.lower())
        
        # Test non-existing drug
        result = self.kb.get_drug_info("NonExistentDrug")
        self.assertIn("No information found", result)
    
    def test_check_drug_interaction(self):
        """Test drug interaction checking."""
        # Test known interaction
        result = self.kb.check_drug_interaction("Metformin", "Lisinopril")
        self.assertIn("interaction", result.lower())
        
        # Test no interaction
        result = self.kb.check_drug_interaction("Drug1", "Drug2")
        self.assertIn("No significant interaction", result)
    
    def test_get_condition_treatment(self):
        """Test condition treatment retrieval."""
        # Test existing condition
        result = self.kb.get_condition_treatment("Hypertension")
        self.assertIn("Lisinopril", result)
        
        # Test non-existing condition
        result = self.kb.get_condition_treatment("NonExistentCondition")
        self.assertIn("No treatment information found", result)
    
    def test_get_dosage_guidelines(self):
        """Test dosage guidelines."""
        patient_factors = {"age": 65, "weight_kg": 70}
        result = self.kb.get_dosage_guidelines("Metformin", patient_factors)
        self.assertIn("Dosage Guidelines", result)
        self.assertIn("elderly", result.lower())
    
    def test_general_search(self):
        """Test general search functionality."""
        result = self.kb.general_search("diabetes")
        self.assertIn("diabetes", result.lower())


class TestPharmacyTools(unittest.TestCase):
    """Test the pharmacy tools."""
    
    def setUp(self):
        self.kb = KnowledgeBaseSimulator()
        self.tools = PharmacyTools(self.kb)
    
    def test_search_drug_info(self):
        """Test SearchDrugInfo tool."""
        result = self.tools.SearchDrugInfo("Metformin")
        self.assertIn("Metformin", result)
        self.assertIsInstance(result, str)
    
    def test_check_drug_interaction(self):
        """Test CheckDrugInteraction tool."""
        result = self.tools.CheckDrugInteraction("Metformin", "Lisinopril")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)
    
    def test_search_condition_treatment(self):
        """Test SearchConditionTreatment tool."""
        result = self.tools.SearchConditionTreatment("Hypertension")
        self.assertIn("Hypertension", result)
        self.assertIsInstance(result, str)
    
    def test_get_dosage_guidelines(self):
        """Test GetDosageGuidelines tool."""
        patient_factors = {"age": 65, "weight_kg": 70}
        result = self.tools.GetDosageGuidelines("Metformin", patient_factors)
        self.assertIsInstance(result, str)
        self.assertIn("Dosage", result)
    
    def test_search_pharmacy_database(self):
        """Test SearchPharmacyDatabase tool."""
        result = self.tools.SearchPharmacyDatabase("diabetes")
        self.assertIsInstance(result, str)
    
    def test_exit_tool(self):
        """Test Exit tool."""
        result = self.tools.Exit()
        self.assertIn("Exit signal received", result)
    
    def test_tool_validation(self):
        """Test tool call validation."""
        # Valid tool call
        is_valid, error = self.tools.validate_tool_call("SearchDrugInfo", {"drug_name": "Metformin"})
        self.assertTrue(is_valid)
        self.assertEqual(error, "")
        
        # Invalid tool name
        is_valid, error = self.tools.validate_tool_call("InvalidTool", {})
        self.assertFalse(is_valid)
        self.assertIn("Unknown tool", error)
        
        # Missing parameter
        is_valid, error = self.tools.validate_tool_call("SearchDrugInfo", {})
        self.assertFalse(is_valid)
        self.assertIn("Missing required parameter", error)
    
    def test_tool_execution(self):
        """Test tool execution with validation."""
        # Valid execution
        result = self.tools.execute_tool_call("SearchDrugInfo", {"drug_name": "Metformin"})
        self.assertIn("Metformin", result)
        
        # Invalid execution
        result = self.tools.execute_tool_call("InvalidTool", {})
        self.assertIn("validation error", result)
    
    def test_tool_call_history(self):
        """Test tool call history tracking."""
        # Clear history
        self.tools.clear_tool_call_history()
        self.assertEqual(len(self.tools.get_tool_call_history()), 0)
        
        # Make some tool calls
        self.tools.SearchDrugInfo("Metformin")
        self.tools.Exit()
        
        # Check history
        history = self.tools.get_tool_call_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["tool_name"], "SearchDrugInfo")
        self.assertEqual(history[1]["tool_name"], "Exit")
    
    def test_usage_stats(self):
        """Test tool usage statistics."""
        # Clear history
        self.tools.clear_tool_call_history()
        
        # Make some tool calls
        self.tools.SearchDrugInfo("Metformin")
        self.tools.SearchDrugInfo("Lisinopril")
        self.tools.Exit()
        
        # Check stats
        stats = self.tools.get_tool_usage_stats()
        self.assertEqual(stats["SearchDrugInfo"], 2)
        self.assertEqual(stats["Exit"], 1)


if __name__ == "__main__":
    unittest.main()

