"""
Pharmacy LLM Agent
Main agent class that integrates Qwen3-4B model with pharmacy tools for answering pharmacy-related questions.
"""

import re
import json
import logging
import torch
from typing import Dict, List, Any, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
try:
    from .pharmacy_tools import PharmacyTools
    from .knowledge_base_simulator import KnowledgeBaseSimulator
except ImportError:
    from pharmacy_tools import PharmacyTools
    from knowledge_base_simulator import KnowledgeBaseSimulator


class PharmacyAgent:
    """
    A pharmacy-focused LLM agent that uses Qwen3-4B model with specialized pharmacy tools
    to answer complex pharmacy-related questions through multi-hop reasoning.
    """
    
    def __init__(self, 
                 model_name: str = "Qwen/Qwen3-4B-Instruct",
                 tools: Optional[PharmacyTools] = None,
                 max_turns: int = 10,
                 device: str = "auto"):
        """
        Initialize the Pharmacy Agent.
        
        Args:
            model_name (str): Hugging Face model name for Qwen3-4B
            tools (PharmacyTools): Pharmacy tools instance
            max_turns (int): Maximum number of reasoning turns
            device (str): Device to run the model on
        """
        self.model_name = model_name
        self.max_turns = max_turns
        self.device = self._setup_device(device)
        
        # Initialize logging
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO)
        
        # Initialize tools
        self.tools = tools or PharmacyTools(KnowledgeBaseSimulator())
        
        # Initialize model and tokenizer
        self.tokenizer = None
        self.model = None
        self._load_model()
        
        # Conversation state
        self.conversation_history = []
        self.current_context = ""
        
        # System prompt for the pharmacy agent
        self.system_prompt = self._create_system_prompt()

    def _setup_device(self, device: str) -> str:
        """Setup the appropriate device for model inference."""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return device

    def _load_model(self):
        """Load the Qwen3-4B model and tokenizer."""
        try:
            self.logger.info(f"Loading model: {self.model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                padding_side="left"
            )
            
            # Ensure pad token is set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with appropriate settings
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if self.device != "cpu" else torch.float32,
                "device_map": "auto" if self.device == "cuda" else None,
            }
            
            if self.device == "cpu":
                model_kwargs["torch_dtype"] = torch.float32
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            
            if self.device != "cuda":  # device_map="auto" handles CUDA placement
                self.model = self.model.to(self.device)
            
            self.model.eval()
            self.logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise

    def _create_system_prompt(self) -> str:
        """Create the system prompt for the pharmacy agent."""
        return f"""You are a specialized pharmacy assistant powered by an AI language model. Your role is to help answer pharmacy-related questions by using available tools to gather accurate information from pharmaceutical databases.

**Available Tools:**
{self.tools.get_tool_signatures()}

**Instructions:**
1. When you receive a pharmacy question, think step-by-step about what information you need to gather.
2. Use the available tools to search for relevant information. You can call multiple tools in sequence.
3. After each tool call, analyze the results and determine if you need more information.
4. When you have gathered sufficient information to answer the question comprehensively, call the Exit() tool.
5. Provide a clear, accurate, and helpful final answer based on the information you've gathered.

**Tool Call Format:**
To call a tool, use this exact format:
TOOL_CALL: ToolName(parameter1="value1", parameter2="value2")

**Important Guidelines:**
- Always prioritize patient safety in your recommendations
- Mention when professional consultation is recommended
- Be clear about limitations of the information provided
- Use evidence-based information from the tools
- If you cannot find specific information, state this clearly

**Example Tool Calls:**
TOOL_CALL: SearchDrugInfo(drug_name="Metformin")
TOOL_CALL: CheckDrugInteraction(drug1="Metformin", drug2="Lisinopril")
TOOL_CALL: GetDosageGuidelines(drug_name="Metformin", patient_factors={{"age": 65, "weight_kg": 70}})
TOOL_CALL: Exit()

Begin by analyzing the user's question and determining what tools you need to use to provide a comprehensive answer."""

    def ask_question(self, question: str) -> str:
        """
        Process a pharmacy question using the agent's reasoning and tool-calling capabilities.
        
        Args:
            question (str): The pharmacy question to answer
            
        Returns:
            str: The comprehensive answer to the question
        """
        self.logger.info(f"Processing question: {question}")
        
        # Reset conversation state
        self.conversation_history = []
        self.current_context = ""
        self.tools.clear_tool_call_history()
        
        # Initialize the conversation
        initial_prompt = f"{self.system_prompt}\n\n**User Question:** {question}\n\n**Your Response:**"
        self.conversation_history.append(f"User: {question}")
        
        current_prompt = initial_prompt
        turn_count = 0
        
        while turn_count < self.max_turns:
            turn_count += 1
            self.logger.info(f"Turn {turn_count}/{self.max_turns}")
            
            # Generate LLM response
            llm_response = self._generate_response(current_prompt)
            self.conversation_history.append(f"Assistant (Turn {turn_count}): {llm_response}")
            
            # Check for tool calls in the response
            tool_calls = self._extract_tool_calls(llm_response)
            
            if not tool_calls:
                # No tool calls found, check if this is a final answer
                if "Exit()" in llm_response or turn_count >= self.max_turns:
                    final_answer = self._extract_final_answer(llm_response)
                    self.logger.info("Conversation completed")
                    return final_answer
                else:
                    # LLM didn't call tools, prompt it to do so
                    current_prompt += f"\n\nAssistant: {llm_response}\n\nPlease use the available tools to gather information about this question. Start by calling an appropriate tool using the TOOL_CALL format."
                    continue
            
            # Execute tool calls
            tool_outputs = []
            exit_called = False
            
            for tool_call in tool_calls:
                tool_name, parameters = tool_call
                
                if tool_name == "Exit":
                    exit_called = True
                    tool_output = self.tools.Exit()
                else:
                    tool_output = self.tools.execute_tool_call(tool_name, parameters)
                
                tool_outputs.append(f"TOOL_OUTPUT ({tool_name}): {tool_output}")
                self.conversation_history.append(f"Tool Output: {tool_output}")
            
            # If Exit was called, extract and return final answer
            if exit_called:
                final_answer = self._extract_final_answer(llm_response)
                if not final_answer.strip():
                    # If no final answer in the response, generate one based on context
                    final_answer = self._generate_final_answer()
                self.logger.info("Exit called - providing final answer")
                return final_answer
            
            # Update prompt with tool outputs
            tool_output_text = "\n".join(tool_outputs)
            current_prompt += f"\n\nAssistant: {llm_response}\n\n{tool_output_text}\n\nBased on the tool outputs above, continue your analysis. If you have enough information to answer the question, call Exit() and provide your final answer. Otherwise, call additional tools as needed."
        
        # Max turns reached
        self.logger.warning("Maximum turns reached, generating final answer")
        return self._generate_final_answer()

    def _generate_response(self, prompt: str, max_new_tokens: int = 512) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt (str): Input prompt
            max_new_tokens (int): Maximum number of new tokens to generate
            
        Returns:
            str: Generated response
        """
        try:
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=4096,  # Adjust based on model's context length
                padding=True
            ).to(self.device)
            
            # Generate response
            with torch.no_grad():
                generation_config = GenerationConfig(
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                
                outputs = self.model.generate(
                    **inputs,
                    generation_config=generation_config
                )
            
            # Decode response
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            return response
            
        except Exception as e:
            self.logger.error(f"Error generating response: {str(e)}")
            return f"Error generating response: {str(e)}"

    def _extract_tool_calls(self, text: str) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Extract tool calls from the LLM response.
        
        Args:
            text (str): LLM response text
            
        Returns:
            List of tuples containing (tool_name, parameters)
        """
        tool_calls = []
        
        # Pattern to match TOOL_CALL: ToolName(parameters)
        pattern = r'TOOL_CALL:\s*(\w+)\s*\((.*?)\)'
        matches = re.findall(pattern, text, re.DOTALL)
        
        for tool_name, params_str in matches:
            try:
                # Parse parameters
                if params_str.strip():
                    # Handle different parameter formats
                    parameters = self._parse_tool_parameters(params_str)
                else:
                    parameters = {}
                
                tool_calls.append((tool_name, parameters))
                
            except Exception as e:
                self.logger.error(f"Error parsing tool call {tool_name}: {str(e)}")
                continue
        
        return tool_calls

    def _parse_tool_parameters(self, params_str: str) -> Dict[str, Any]:
        """
        Parse tool parameters from string format.
        
        Args:
            params_str (str): Parameter string
            
        Returns:
            Dict of parsed parameters
        """
        parameters = {}
        
        # Handle simple key="value" format
        param_pattern = r'(\w+)=(["\'])(.*?)\2'
        matches = re.findall(param_pattern, params_str)
        
        for param_name, quote, param_value in matches:
            parameters[param_name] = param_value
        
        # Handle dictionary parameters like patient_factors={"age": 65}
        dict_pattern = r'(\w+)=(\{.*?\})'
        dict_matches = re.findall(dict_pattern, params_str)
        
        for param_name, dict_str in dict_matches:
            try:
                # Safe evaluation of dictionary
                dict_value = json.loads(dict_str.replace("'", '"'))
                parameters[param_name] = dict_value
            except:
                # Fallback to string if JSON parsing fails
                parameters[param_name] = dict_str
        
        return parameters

    def _extract_final_answer(self, text: str) -> str:
        """
        Extract the final answer from LLM response.
        
        Args:
            text (str): LLM response text
            
        Returns:
            str: Extracted final answer
        """
        # Look for final answer after Exit() call
        if "Exit()" in text:
            parts = text.split("Exit()")
            if len(parts) > 1:
                return parts[-1].strip()
        
        # If no explicit final answer, return the whole response
        return text.strip()

    def _generate_final_answer(self) -> str:
        """
        Generate a final answer based on the conversation context.
        
        Returns:
            str: Final answer
        """
        context = "\n".join(self.conversation_history[-5:])  # Last 5 exchanges
        
        final_prompt = f"""Based on the following conversation and tool outputs, provide a comprehensive final answer to the user's pharmacy question:

{context}

Please provide a clear, accurate, and helpful final answer based on the information gathered:"""
        
        return self._generate_response(final_prompt, max_new_tokens=300)

    def get_conversation_history(self) -> List[str]:
        """Get the conversation history."""
        return self.conversation_history.copy()

    def get_tool_usage_stats(self) -> Dict[str, int]:
        """Get tool usage statistics."""
        return self.tools.get_tool_usage_stats()

    def reset_conversation(self):
        """Reset the conversation state."""
        self.conversation_history = []
        self.current_context = ""
        self.tools.clear_tool_call_history()
        self.logger.info("Conversation state reset")

    def set_max_turns(self, max_turns: int):
        """Set the maximum number of reasoning turns."""
        self.max_turns = max_turns
        self.logger.info(f"Max turns set to: {max_turns}")

    def get_available_tools(self) -> Dict[str, Any]:
        """Get information about available tools."""
        return self.tools.available_tools

    def validate_model_loading(self) -> bool:
        """
        Validate that the model is properly loaded and functional.
        
        Returns:
            bool: True if model is working, False otherwise
        """
        try:
            test_prompt = "Hello, this is a test."
            response = self._generate_response(test_prompt, max_new_tokens=10)
            return len(response) > 0
        except Exception as e:
            self.logger.error(f"Model validation failed: {str(e)}")
            return False

