"""
Main Application for Pharmacy LLM Agent
Entry point for running the pharmacy agent with Qwen3-4B model.
"""

import os
import sys
import logging
import argparse
from typing import Optional

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from .pharmacy_agent import PharmacyAgent
from .pharmacy_tools import PharmacyTools
from .knowledge_base_simulator import KnowledgeBaseSimulator
from .training import PharmacyTrainer, TrainingConfig


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('pharmacy_agent.log')
        ]
    )


def run_interactive_mode(model_path: Optional[str] = None):
    """Run the agent in interactive mode."""
    print("🏥 Pharmacy LLM Agent - Interactive Mode")
    print("=" * 50)
    
    # Initialize components
    kb_simulator = KnowledgeBaseSimulator()
    pharmacy_tools = PharmacyTools(kb_simulator)
    
    # Initialize agent
    model_name = model_path or "Qwen/Qwen3-4B-Instruct"
    print(f"Loading model: {model_name}")
    
    try:
        agent = PharmacyAgent(model_name=model_name, tools=pharmacy_tools)
        
        # Validate model loading
        if not agent.validate_model_loading():
            print("❌ Model validation failed. Please check your setup.")
            return
        
        print("✅ Model loaded successfully!")
        print("\nAvailable commands:")
        print("  - Type your pharmacy question")
        print("  - Type 'help' for available tools")
        print("  - Type 'stats' for usage statistics")
        print("  - Type 'history' to see conversation history")
        print("  - Type 'reset' to reset conversation")
        print("  - Type 'quit' to exit")
        print("\n" + "=" * 50)
        
        while True:
            try:
                user_input = input("\n🔍 Your pharmacy question: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == 'quit':
                    print("👋 Goodbye!")
                    break
                
                elif user_input.lower() == 'help':
                    print("\n📋 Available Tools:")
                    print(agent.tools.get_tool_signatures())
                    continue
                
                elif user_input.lower() == 'stats':
                    stats = agent.get_tool_usage_stats()
                    print("\n📊 Tool Usage Statistics:")
                    for tool, count in stats.items():
                        print(f"  {tool}: {count} times")
                    continue
                
                elif user_input.lower() == 'history':
                    history = agent.get_conversation_history()
                    print("\n📜 Conversation History:")
                    for entry in history[-10:]:  # Last 10 entries
                        print(f"  {entry}")
                    continue
                
                elif user_input.lower() == 'reset':
                    agent.reset_conversation()
                    print("🔄 Conversation reset!")
                    continue
                
                # Process pharmacy question
                print("\n🤔 Thinking and gathering information...")
                answer = agent.ask_question(user_input)
                
                print("\n💊 Answer:")
                print("-" * 30)
                print(answer)
                print("-" * 30)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")
                logging.error(f"Error in interactive mode: {str(e)}")
    
    except Exception as e:
        print(f"❌ Failed to initialize agent: {str(e)}")
        logging.error(f"Failed to initialize agent: {str(e)}")


def run_batch_mode(questions_file: str, output_file: str, model_path: Optional[str] = None):
    """Run the agent in batch mode on a file of questions."""
    print(f"🏥 Pharmacy LLM Agent - Batch Mode")
    print(f"Input: {questions_file}")
    print(f"Output: {output_file}")
    print("=" * 50)
    
    # Initialize components
    kb_simulator = KnowledgeBaseSimulator()
    pharmacy_tools = PharmacyTools(kb_simulator)
    
    # Initialize agent
    model_name = model_path or "Qwen/Qwen3-4B-Instruct"
    agent = PharmacyAgent(model_name=model_name, tools=pharmacy_tools)
    
    try:
        # Read questions
        with open(questions_file, 'r') as f:
            questions = [line.strip() for line in f if line.strip()]
        
        print(f"Processing {len(questions)} questions...")
        
        results = []
        for i, question in enumerate(questions, 1):
            print(f"Processing question {i}/{len(questions)}: {question[:50]}...")
            
            try:
                agent.reset_conversation()
                answer = agent.ask_question(question)
                
                results.append({
                    "question": question,
                    "answer": answer,
                    "status": "success"
                })
                
            except Exception as e:
                print(f"Error processing question {i}: {str(e)}")
                results.append({
                    "question": question,
                    "answer": f"Error: {str(e)}",
                    "status": "error"
                })
        
        # Save results
        import json
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✅ Batch processing completed. Results saved to {output_file}")
        
        # Print summary
        successful = sum(1 for r in results if r["status"] == "success")
        print(f"📊 Summary: {successful}/{len(questions)} questions processed successfully")
        
    except Exception as e:
        print(f"❌ Error in batch mode: {str(e)}")
        logging.error(f"Error in batch mode: {str(e)}")


def run_training_mode(config_file: Optional[str] = None):
    """Run the training pipeline."""
    print("🏥 Pharmacy LLM Agent - Training Mode")
    print("=" * 50)
    
    # Load training configuration
    if config_file and os.path.exists(config_file):
        import json
        with open(config_file, 'r') as f:
            config_dict = json.load(f)
        config = TrainingConfig(**config_dict)
    else:
        # Use default configuration
        config = TrainingConfig(
            model_name="Qwen/Qwen3-4B-Instruct",
            output_dir="./models/pharmacy_agent",
            sft_epochs=2,
            rl_epochs=1,
            batch_size=2,
            num_trajectories_per_question=3,
        )
    
    print(f"Training configuration:")
    print(f"  Model: {config.model_name}")
    print(f"  Output directory: {config.output_dir}")
    print(f"  SFT epochs: {config.sft_epochs}")
    print(f"  RL epochs: {config.rl_epochs}")
    print(f"  Batch size: {config.batch_size}")
    
    try:
        trainer = PharmacyTrainer(config)
        final_model_path = trainer.full_training_pipeline(num_questions=20)
        
        print(f"✅ Training completed successfully!")
        print(f"📁 Final model saved to: {final_model_path}")
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        logging.error(f"Training failed: {str(e)}")


def run_demo_mode():
    """Run a demonstration with sample questions."""
    print("🏥 Pharmacy LLM Agent - Demo Mode")
    print("=" * 50)
    
    # Sample questions for demonstration
    demo_questions = [
        "What are the side effects of Metformin?",
        "Can I take Metformin and Lisinopril together?",
        "What is the recommended dosage of Lisinopril for an elderly patient?",
        "What medications are used to treat hypertension?",
        "What are the contraindications for Warfarin?"
    ]
    
    # Initialize components
    kb_simulator = KnowledgeBaseSimulator()
    pharmacy_tools = PharmacyTools(kb_simulator)
    
    print("Initializing agent...")
    try:
        agent = PharmacyAgent(model_name="Qwen/Qwen3-4B-Instruct", tools=pharmacy_tools)
        
        print("✅ Agent initialized successfully!")
        print(f"\nRunning demo with {len(demo_questions)} sample questions:")
        
        for i, question in enumerate(demo_questions, 1):
            print(f"\n{'='*60}")
            print(f"Demo Question {i}: {question}")
            print('='*60)
            
            try:
                agent.reset_conversation()
                answer = agent.ask_question(question)
                
                print("💊 Answer:")
                print(answer)
                
            except Exception as e:
                print(f"❌ Error: {str(e)}")
        
        print(f"\n{'='*60}")
        print("📊 Demo Statistics:")
        stats = agent.get_tool_usage_stats()
        for tool, count in stats.items():
            print(f"  {tool}: {count} times")
        
    except Exception as e:
        print(f"❌ Failed to run demo: {str(e)}")
        logging.error(f"Failed to run demo: {str(e)}")


def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(description="Pharmacy LLM Agent")
    parser.add_argument("--mode", choices=["interactive", "batch", "training", "demo"], 
                       default="interactive", help="Run mode")
    parser.add_argument("--model", type=str, help="Path to trained model (optional)")
    parser.add_argument("--questions", type=str, help="Questions file for batch mode")
    parser.add_argument("--output", type=str, help="Output file for batch mode")
    parser.add_argument("--config", type=str, help="Training config file")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], 
                       default="INFO", help="Logging level")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Run appropriate mode
    if args.mode == "interactive":
        run_interactive_mode(args.model)
    
    elif args.mode == "batch":
        if not args.questions or not args.output:
            print("❌ Batch mode requires --questions and --output arguments")
            return
        run_batch_mode(args.questions, args.output, args.model)
    
    elif args.mode == "training":
        run_training_mode(args.config)
    
    elif args.mode == "demo":
        run_demo_mode()


if __name__ == "__main__":
    main()

