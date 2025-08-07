"""
Training Module for Pharmacy LLM Agent
Implements the two-stage ToolTrain framework: Rejection-sampled SFT and Tool-integrated RL.
"""

import os
import json
import logging
import torch
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from .pharmacy_agent import PharmacyAgent
from .pharmacy_tools import PharmacyTools
from .knowledge_base_simulator import KnowledgeBaseSimulator


@dataclass
class TrainingConfig:
    """Configuration for training the pharmacy agent."""
    model_name: str = "Qwen/Qwen3-4B-Instruct"
    output_dir: str = "./models/pharmacy_agent"
    sft_epochs: int = 3
    rl_epochs: int = 1
    batch_size: int = 4
    learning_rate: float = 5e-5
    max_length: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    num_trajectories_per_question: int = 5
    min_trajectory_quality: float = 0.5
    device: str = "auto"


class PharmacyDataGenerator:
    """Generates training data for pharmacy questions and trajectories."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Sample pharmacy questions for training
        self.sample_questions = [
            "What are the side effects of Metformin?",
            "Can I take Metformin and Lisinopril together?",
            "What is the recommended dosage of Lisinopril for an elderly patient?",
            "What medications are used to treat hypertension?",
            "What are the contraindications for Warfarin?",
            "How does Atorvastatin work?",
            "What should I know about drug interactions with Warfarin?",
            "What are the first-line treatments for type 2 diabetes?",
            "What are the common side effects of ACE inhibitors?",
            "How should Metformin be dosed in patients with kidney problems?",
            "What are the signs of lactic acidosis from Metformin?",
            "What blood tests are needed when taking statins?",
            "Can pregnant women take Lisinopril?",
            "What is the difference between Lisinopril and Amlodipine?",
            "How do I manage a patient on Warfarin therapy?",
            "What are the symptoms of statin-induced myopathy?",
            "Which diabetes medications can cause weight loss?",
            "What are the monitoring requirements for ACE inhibitors?",
            "How do calcium channel blockers work?",
            "What are the drug interactions with Atorvastatin?"
        ]
        
        # Ground truth answers for evaluation
        self.ground_truth_answers = {
            "What are the side effects of Metformin?": {
                "key_points": ["nausea", "diarrhea", "stomach upset", "metallic taste", "lactic acidosis"],
                "quality_score": 1.0
            },
            "Can I take Metformin and Lisinopril together?": {
                "key_points": ["moderate interaction", "kidney function", "monitor closely"],
                "quality_score": 1.0
            },
            "What is the recommended dosage of Lisinopril for an elderly patient?": {
                "key_points": ["start low", "2.5-5 mg", "elderly", "kidney function"],
                "quality_score": 1.0
            }
            # Add more ground truth answers as needed
        }

    def generate_training_questions(self, num_questions: int = 100) -> List[str]:
        """Generate a list of training questions."""
        # For now, cycle through sample questions
        questions = []
        for i in range(num_questions):
            questions.append(self.sample_questions[i % len(self.sample_questions)])
        return questions

    def evaluate_trajectory_quality(self, question: str, trajectory: str, final_answer: str) -> float:
        """
        Evaluate the quality of a trajectory based on the final answer.
        
        Args:
            question (str): The original question
            trajectory (str): The tool-use trajectory
            final_answer (str): The final answer provided
            
        Returns:
            float: Quality score between 0 and 1
        """
        if question not in self.ground_truth_answers:
            # For questions without ground truth, use heuristic evaluation
            return self._heuristic_evaluation(trajectory, final_answer)
        
        ground_truth = self.ground_truth_answers[question]
        key_points = ground_truth["key_points"]
        
        # Check how many key points are covered in the final answer
        covered_points = 0
        final_answer_lower = final_answer.lower()
        
        for point in key_points:
            if point.lower() in final_answer_lower:
                covered_points += 1
        
        # Calculate quality score
        coverage_score = covered_points / len(key_points)
        
        # Bonus for using tools appropriately
        tool_usage_score = self._evaluate_tool_usage(trajectory)
        
        # Combined score
        quality_score = 0.7 * coverage_score + 0.3 * tool_usage_score
        
        return min(quality_score, 1.0)

    def _heuristic_evaluation(self, trajectory: str, final_answer: str) -> float:
        """Heuristic evaluation for trajectories without ground truth."""
        score = 0.0
        
        # Check if tools were used
        if "TOOL_CALL:" in trajectory:
            score += 0.3
        
        # Check if Exit was called
        if "Exit()" in trajectory:
            score += 0.2
        
        # Check answer length (reasonable answers should be substantial)
        if len(final_answer.split()) > 20:
            score += 0.3
        
        # Check for pharmacy-related keywords
        pharmacy_keywords = ["drug", "medication", "dose", "side effect", "interaction", "treatment"]
        for keyword in pharmacy_keywords:
            if keyword.lower() in final_answer.lower():
                score += 0.05
        
        return min(score, 1.0)

    def _evaluate_tool_usage(self, trajectory: str) -> float:
        """Evaluate the appropriateness of tool usage in the trajectory."""
        score = 0.0
        
        # Count tool calls
        tool_calls = trajectory.count("TOOL_CALL:")
        
        if tool_calls == 0:
            return 0.0
        elif tool_calls <= 3:
            score += 0.5  # Appropriate number of tool calls
        else:
            score += 0.2  # Too many tool calls might indicate inefficiency
        
        # Check for appropriate tool selection
        if "SearchDrugInfo" in trajectory:
            score += 0.2
        if "CheckDrugInteraction" in trajectory:
            score += 0.2
        if "Exit()" in trajectory:
            score += 0.3
        
        return min(score, 1.0)


class PharmacyTrainer:
    """Main trainer class implementing the ToolTrain framework."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.data_generator = PharmacyDataGenerator()
        
        # Setup device
        if config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.device
        
        self.logger.info(f"Using device: {self.device}")

    def run_sft_training(self, questions: List[str]) -> str:
        """
        Run rejection-sampled supervised fine-tuning.
        
        Args:
            questions (List[str]): List of training questions
            
        Returns:
            str: Path to the fine-tuned model
        """
        self.logger.info("Starting SFT training phase")
        
        # Generate trajectories
        trajectories = self._generate_trajectories(questions)
        
        # Filter high-quality trajectories
        high_quality_trajectories = self._filter_trajectories(trajectories)
        
        self.logger.info(f"Selected {len(high_quality_trajectories)} high-quality trajectories from {len(trajectories)} total")
        
        # Prepare training data
        train_dataset = self._prepare_sft_dataset(high_quality_trajectories)
        
        # Fine-tune model
        sft_model_path = self._run_sft(train_dataset)
        
        self.logger.info(f"SFT training completed. Model saved to: {sft_model_path}")
        return sft_model_path

    def run_rl_training(self, sft_model_path: str, questions: List[str]) -> str:
        """
        Run tool-integrated reinforcement learning.
        
        Args:
            sft_model_path (str): Path to the SFT model
            questions (List[str]): List of training questions
            
        Returns:
            str: Path to the RL-trained model
        """
        self.logger.info("Starting RL training phase")
        
        # Load SFT model
        agent = PharmacyAgent(model_name=sft_model_path)
        
        # Generate trajectories and compute rewards
        rl_data = self._generate_rl_data(agent, questions)
        
        # Run RL training
        rl_model_path = self._run_rl_training(sft_model_path, rl_data)
        
        self.logger.info(f"RL training completed. Model saved to: {rl_model_path}")
        return rl_model_path

    def _generate_trajectories(self, questions: List[str]) -> List[Dict[str, Any]]:
        """Generate trajectories for the given questions."""
        self.logger.info(f"Generating trajectories for {len(questions)} questions")
        
        # Use base model to generate trajectories
        agent = PharmacyAgent(model_name=self.config.model_name)
        
        trajectories = []
        
        for question in questions:
            for _ in range(self.config.num_trajectories_per_question):
                try:
                    # Reset agent state
                    agent.reset_conversation()
                    
                    # Generate answer
                    answer = agent.ask_question(question)
                    
                    # Get conversation history as trajectory
                    conversation = agent.get_conversation_history()
                    trajectory_text = "\n".join(conversation)
                    
                    # Evaluate quality
                    quality_score = self.data_generator.evaluate_trajectory_quality(
                        question, trajectory_text, answer
                    )
                    
                    trajectories.append({
                        "question": question,
                        "trajectory": trajectory_text,
                        "answer": answer,
                        "quality_score": quality_score
                    })
                    
                except Exception as e:
                    self.logger.error(f"Error generating trajectory for question '{question}': {str(e)}")
                    continue
        
        return trajectories

    def _filter_trajectories(self, trajectories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter high-quality trajectories for SFT."""
        high_quality = []
        
        for trajectory in trajectories:
            if trajectory["quality_score"] >= self.config.min_trajectory_quality:
                high_quality.append(trajectory)
        
        return high_quality

    def _prepare_sft_dataset(self, trajectories: List[Dict[str, Any]]) -> Dataset:
        """Prepare dataset for SFT training."""
        texts = []
        
        for trajectory in trajectories:
            # Format as instruction-following data
            text = f"Question: {trajectory['question']}\n\nTrajectory: {trajectory['trajectory']}\n\nAnswer: {trajectory['answer']}"
            texts.append(text)
        
        return Dataset.from_dict({"text": texts})

    def _run_sft(self, dataset: Dataset) -> str:
        """Run supervised fine-tuning."""
        self.logger.info("Running supervised fine-tuning")
        
        # Load model and tokenizer
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Tokenize dataset
        def tokenize_function(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                padding=True,
                max_length=self.config.max_length
            )
        
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        
        # Training arguments
        sft_output_dir = os.path.join(self.config.output_dir, "sft")
        training_args = TrainingArguments(
            output_dir=sft_output_dir,
            num_train_epochs=self.config.sft_epochs,
            per_device_train_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            logging_steps=10,
            save_steps=500,
            save_total_limit=2,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
        )
        
        # Train
        trainer.train()
        
        # Save model
        trainer.save_model()
        tokenizer.save_pretrained(sft_output_dir)
        
        return sft_output_dir

    def _generate_rl_data(self, agent: PharmacyAgent, questions: List[str]) -> List[Dict[str, Any]]:
        """Generate data for RL training with reward scores."""
        self.logger.info("Generating RL training data")
        
        rl_data = []
        
        for question in questions:
            trajectories = []
            
            # Generate multiple trajectories for each question
            for _ in range(self.config.num_trajectories_per_question):
                try:
                    agent.reset_conversation()
                    answer = agent.ask_question(question)
                    conversation = agent.get_conversation_history()
                    trajectory_text = "\n".join(conversation)
                    
                    # Calculate reward (nDCG-like score)
                    reward = self.data_generator.evaluate_trajectory_quality(
                        question, trajectory_text, answer
                    )
                    
                    trajectories.append({
                        "trajectory": trajectory_text,
                        "answer": answer,
                        "reward": reward
                    })
                    
                except Exception as e:
                    self.logger.error(f"Error in RL data generation: {str(e)}")
                    continue
            
            rl_data.append({
                "question": question,
                "trajectories": trajectories
            })
        
        return rl_data

    def _run_rl_training(self, sft_model_path: str, rl_data: List[Dict[str, Any]]) -> str:
        """Run reinforcement learning training."""
        self.logger.info("Running RL training")
        
        # For this implementation, we'll use a simplified RL approach
        # In a full implementation, you would use PPO or similar algorithms
        
        rl_output_dir = os.path.join(self.config.output_dir, "rl")
        os.makedirs(rl_output_dir, exist_ok=True)
        
        # Load the SFT model
        model = AutoModelForCausalLM.from_pretrained(
            sft_model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        
        tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
        
        # Simplified RL: Fine-tune on high-reward trajectories
        high_reward_texts = []
        
        for item in rl_data:
            question = item["question"]
            trajectories = item["trajectories"]
            
            # Select top trajectories by reward
            sorted_trajectories = sorted(trajectories, key=lambda x: x["reward"], reverse=True)
            top_trajectories = sorted_trajectories[:2]  # Top 2 trajectories
            
            for traj in top_trajectories:
                if traj["reward"] > 0.7:  # Only high-reward trajectories
                    text = f"Question: {question}\n\nTrajectory: {traj['trajectory']}\n\nAnswer: {traj['answer']}"
                    high_reward_texts.append(text)
        
        if high_reward_texts:
            # Create dataset and fine-tune
            rl_dataset = Dataset.from_dict({"text": high_reward_texts})
            
            def tokenize_function(examples):
                return tokenizer(
                    examples["text"],
                    truncation=True,
                    padding=True,
                    max_length=self.config.max_length
                )
            
            tokenized_dataset = rl_dataset.map(tokenize_function, batched=True)
            
            training_args = TrainingArguments(
                output_dir=rl_output_dir,
                num_train_epochs=self.config.rl_epochs,
                per_device_train_batch_size=self.config.batch_size,
                learning_rate=self.config.learning_rate * 0.5,  # Lower learning rate for RL
                logging_steps=10,
                save_steps=500,
                save_total_limit=1,
                remove_unused_columns=False,
            )
            
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=tokenizer,
                mlm=False,
            )
            
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_dataset,
                data_collator=data_collator,
            )
            
            trainer.train()
            trainer.save_model()
            tokenizer.save_pretrained(rl_output_dir)
        
        return rl_output_dir

    def full_training_pipeline(self, num_questions: int = 50) -> str:
        """
        Run the complete training pipeline: SFT + RL.
        
        Args:
            num_questions (int): Number of training questions to use
            
        Returns:
            str: Path to the final trained model
        """
        self.logger.info("Starting full training pipeline")
        
        # Generate training questions
        questions = self.data_generator.generate_training_questions(num_questions)
        
        # Run SFT
        sft_model_path = self.run_sft_training(questions)
        
        # Run RL
        final_model_path = self.run_rl_training(sft_model_path, questions)
        
        self.logger.info(f"Training pipeline completed. Final model: {final_model_path}")
        return final_model_path


def main():
    """Main training function."""
    logging.basicConfig(level=logging.INFO)
    
    # Training configuration
    config = TrainingConfig(
        model_name="Qwen/Qwen3-4B-Instruct",
        output_dir="./models/pharmacy_agent",
        sft_epochs=2,  # Reduced for demo
        rl_epochs=1,
        batch_size=2,  # Small batch size for demo
        num_trajectories_per_question=3,  # Reduced for demo
    )
    
    # Initialize trainer
    trainer = PharmacyTrainer(config)
    
    # Run training
    final_model_path = trainer.full_training_pipeline(num_questions=10)  # Small dataset for demo
    
    print(f"Training completed! Final model saved to: {final_model_path}")


if __name__ == "__main__":
    main()

