"""
Pharmacy Tools for LLM Agent
Provides specialized tools for interacting with pharmaceutical knowledge bases.
"""

import json
import logging
from typing import Dict, Any, Optional
try:
    from .knowledge_base_simulator import KnowledgeBaseSimulator
except ImportError:
    from knowledge_base_simulator import KnowledgeBaseSimulator


class PharmacyTools:
    """
    A collection of specialized tools for pharmacy-related queries.
    These tools enable the LLM to interact with pharmaceutical knowledge bases
    and perform specific data retrieval tasks.
    """
    
    def __init__(self, knowledge_base_simulator: Optional[KnowledgeBaseSimulator] = None):
        """
        Initialize pharmacy tools with a knowledge base simulator.
        
        Args:
            knowledge_base_simulator: Instance of KnowledgeBaseSimulator
        """
        self.kb = knowledge_base_simulator or KnowledgeBaseSimulator()
        self.tool_call_history = []
        self.logger = logging.getLogger(__name__)
        
        # Define available tools for the LLM
        self.available_tools = {
            "SearchDrugInfo": {
                "description": "Retrieves comprehensive information about a specific drug including uses, side effects, dosage, and contraindications",
                "parameters": {
                    "drug_name": "str - The name of the drug to search for"
                },
                "example": "SearchDrugInfo('Metformin')"
            },
            "CheckDrugInteraction": {
                "description": "Identifies potential interactions between two specified drugs",
                "parameters": {
                    "drug1": "str - The name of the first drug",
                    "drug2": "str - The name of the second drug"
                },
                "example": "CheckDrugInteraction('Metformin', 'Lisinopril')"
            },
            "SearchConditionTreatment": {
                "description": "Finds common drug treatments for a given medical condition",
                "parameters": {
                    "condition": "str - The medical condition to search treatments for"
                },
                "example": "SearchConditionTreatment('Hypertension')"
            },
            "GetDosageGuidelines": {
                "description": "Provides dosage recommendations based on the drug and relevant patient factors",
                "parameters": {
                    "drug_name": "str - The name of the drug",
                    "patient_factors": "dict - Dictionary of patient factors (e.g., {'age': 65, 'weight_kg': 70, 'kidney_function': 'normal'})"
                },
                "example": "GetDosageGuidelines('Metformin', {'age': 65, 'weight_kg': 70})"
            },
            "SearchPharmacyDatabase": {
                "description": "A general search tool for the pharmacy database using keywords",
                "parameters": {
                    "keyword": "str - The keyword to search for across the database"
                },
                "example": "SearchPharmacyDatabase('diabetes')"
            },
            "Exit": {
                "description": "Signals that the LLM has gathered all necessary information and is ready to provide a final answer",
                "parameters": {},
                "example": "Exit()"
            }
        }

    def SearchDrugInfo(self, drug_name: str) -> str:
        """
        Retrieves comprehensive information about a specific drug.
        
        Args:
            drug_name (str): The name of the drug to search for
            
        Returns:
            str: Comprehensive drug information including uses, side effects, dosage, and contraindications
        """
        self._log_tool_call("SearchDrugInfo", {"drug_name": drug_name})
        
        try:
            result = self.kb.get_drug_info(drug_name)
            self.logger.info(f"Successfully retrieved drug info for: {drug_name}")
            return result
        except Exception as e:
            error_msg = f"Error retrieving drug information for '{drug_name}': {str(e)}"
            self.logger.error(error_msg)
            return error_msg

    def CheckDrugInteraction(self, drug1: str, drug2: str) -> str:
        """
        Identifies potential interactions between two specified drugs.
        
        Args:
            drug1 (str): The name of the first drug
            drug2 (str): The name of the second drug
            
        Returns:
            str: Information about potential drug interactions including severity and management
        """
        self._log_tool_call("CheckDrugInteraction", {"drug1": drug1, "drug2": drug2})
        
        try:
            result = self.kb.check_drug_interaction(drug1, drug2)
            self.logger.info(f"Successfully checked interaction between: {drug1} and {drug2}")
            return result
        except Exception as e:
            error_msg = f"Error checking drug interaction between '{drug1}' and '{drug2}': {str(e)}"
            self.logger.error(error_msg)
            return error_msg

    def SearchConditionTreatment(self, condition: str) -> str:
        """
        Finds common drug treatments for a given medical condition.
        
        Args:
            condition (str): The medical condition to search treatments for
            
        Returns:
            str: List of common drug treatments for the specified condition
        """
        self._log_tool_call("SearchConditionTreatment", {"condition": condition})
        
        try:
            result = self.kb.get_condition_treatment(condition)
            self.logger.info(f"Successfully retrieved treatments for: {condition}")
            return result
        except Exception as e:
            error_msg = f"Error retrieving treatments for '{condition}': {str(e)}"
            self.logger.error(error_msg)
            return error_msg

    def GetDosageGuidelines(self, drug_name: str, patient_factors: Dict[str, Any]) -> str:
        """
        Provides dosage recommendations based on the drug and relevant patient factors.
        
        Args:
            drug_name (str): The name of the drug
            patient_factors (dict): Dictionary of patient factors such as age, weight, kidney function
            
        Returns:
            str: Dosage guidelines tailored to the patient factors
        """
        self._log_tool_call("GetDosageGuidelines", {"drug_name": drug_name, "patient_factors": patient_factors})
        
        try:
            result = self.kb.get_dosage_guidelines(drug_name, patient_factors)
            self.logger.info(f"Successfully retrieved dosage guidelines for: {drug_name}")
            return result
        except Exception as e:
            error_msg = f"Error retrieving dosage guidelines for '{drug_name}': {str(e)}"
            self.logger.error(error_msg)
            return error_msg

    def SearchPharmacyDatabase(self, keyword: str) -> str:
        """
        A general search tool for the pharmacy database using keywords.
        
        Args:
            keyword (str): The keyword to search for across the database
            
        Returns:
            str: General search results from the pharmacy database
        """
        self._log_tool_call("SearchPharmacyDatabase", {"keyword": keyword})
        
        try:
            result = self.kb.general_search(keyword)
            self.logger.info(f"Successfully performed general search for: {keyword}")
            return result
        except Exception as e:
            error_msg = f"Error performing general search for '{keyword}': {str(e)}"
            self.logger.error(error_msg)
            return error_msg

    def Exit(self) -> str:
        """
        Signals that the LLM has gathered all necessary information and is ready to provide a final answer.
        
        Returns:
            str: Confirmation message indicating readiness to provide final answer
        """
        self._log_tool_call("Exit", {})
        
        self.logger.info("Exit tool called - ready to provide final answer")
        return "Exit signal received. All necessary information has been gathered. Ready to provide final answer based on the collected data."

    def get_tool_signatures(self) -> str:
        """
        Generate a formatted string of all available tool signatures for the LLM prompt.
        
        Returns:
            str: Formatted tool signatures with descriptions and examples
        """
        signatures = []
        for tool_name, tool_info in self.available_tools.items():
            signature = f"{tool_name}("
            if tool_info["parameters"]:
                params = []
                for param_name, param_desc in tool_info["parameters"].items():
                    params.append(f"{param_name}: {param_desc}")
                signature += ", ".join(params)
            signature += ")"
            
            signatures.append(f"""
**{signature}**
Description: {tool_info['description']}
Example: {tool_info['example']}
            """.strip())
        
        return "\n\n".join(signatures)

    def get_tool_call_history(self) -> list:
        """
        Get the history of tool calls made during the current session.
        
        Returns:
            list: List of tool call records
        """
        return self.tool_call_history.copy()

    def clear_tool_call_history(self):
        """Clear the tool call history."""
        self.tool_call_history.clear()
        self.logger.info("Tool call history cleared")

    def _log_tool_call(self, tool_name: str, parameters: Dict[str, Any]):
        """
        Log a tool call for tracking and debugging purposes.
        
        Args:
            tool_name (str): Name of the tool being called
            parameters (dict): Parameters passed to the tool
        """
        call_record = {
            "tool_name": tool_name,
            "parameters": parameters,
            "timestamp": self._get_timestamp()
        }
        self.tool_call_history.append(call_record)

    def _get_timestamp(self) -> str:
        """Get current timestamp as string."""
        from datetime import datetime
        return datetime.now().isoformat()

    def validate_tool_call(self, tool_name: str, parameters: Dict[str, Any]) -> tuple[bool, str]:
        """
        Validate a tool call before execution.
        
        Args:
            tool_name (str): Name of the tool to validate
            parameters (dict): Parameters for the tool call
            
        Returns:
            tuple: (is_valid, error_message)
        """
        if tool_name not in self.available_tools:
            return False, f"Unknown tool: {tool_name}. Available tools: {', '.join(self.available_tools.keys())}"
        
        tool_info = self.available_tools[tool_name]
        required_params = tool_info["parameters"]
        
        # Check required parameters
        for param_name in required_params:
            if param_name not in parameters:
                return False, f"Missing required parameter '{param_name}' for tool '{tool_name}'"
        
        # Type validation for specific tools
        if tool_name == "GetDosageGuidelines":
            if not isinstance(parameters.get("patient_factors"), dict):
                return False, "Parameter 'patient_factors' must be a dictionary"
        
        return True, ""

    def execute_tool_call(self, tool_name: str, parameters: Dict[str, Any]) -> str:
        """
        Execute a tool call with validation.
        
        Args:
            tool_name (str): Name of the tool to execute
            parameters (dict): Parameters for the tool call
            
        Returns:
            str: Tool execution result or error message
        """
        # Validate the tool call
        is_valid, error_msg = self.validate_tool_call(tool_name, parameters)
        if not is_valid:
            return f"Tool call validation error: {error_msg}"
        
        # Execute the tool
        try:
            tool_method = getattr(self, tool_name)
            if parameters:
                return tool_method(**parameters)
            else:
                return tool_method()
        except Exception as e:
            error_msg = f"Error executing tool '{tool_name}': {str(e)}"
            self.logger.error(error_msg)
            return error_msg

    def get_available_drugs(self) -> list:
        """Get list of available drugs in the knowledge base."""
        return self.kb.get_available_drugs()

    def get_available_conditions(self) -> list:
        """Get list of available conditions in the knowledge base."""
        return self.kb.get_available_conditions()

    def get_tool_usage_stats(self) -> Dict[str, int]:
        """
        Get usage statistics for each tool.
        
        Returns:
            dict: Tool usage counts
        """
        stats = {}
        for record in self.tool_call_history:
            tool_name = record["tool_name"]
            stats[tool_name] = stats.get(tool_name, 0) + 1
        return stats

