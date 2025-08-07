# Pharmacy LLM Agent

A specialized pharmacy-focused Large Language Model (LLM) agent system built using the Qwen3-4B model and inspired by the ToolTrain framework. This system leverages specialized pharmacy tools and a two-stage training approach (Rejection-sampled SFT + Tool-integrated RL) to accurately answer complex pharmacy-related questions.

## 🏗️ Architecture

The system follows a modular architecture with the following key components:

- **Qwen3-4B LLM Core**: The brain of the agent, responsible for understanding queries, reasoning, and tool selection
- **Pharmacy Tools**: Specialized tools for interacting with pharmaceutical knowledge bases
- **Knowledge Base Simulator**: A comprehensive pharmaceutical database simulator
- **Training Pipeline**: Two-stage ToolTrain framework implementation

## 🛠️ Features

### Pharmacy Tools
- `SearchDrugInfo(drug_name)`: Comprehensive drug information retrieval
- `CheckDrugInteraction(drug1, drug2)`: Drug interaction checking
- `SearchConditionTreatment(condition)`: Treatment options for medical conditions
- `GetDosageGuidelines(drug_name, patient_factors)`: Patient-specific dosage recommendations
- `SearchPharmacyDatabase(keyword)`: General pharmacy database search
- `Exit()`: Signals completion of information gathering

### Training Framework
- **Rejection-sampled SFT**: Fine-tuning on high-quality tool-use trajectories
- **Tool-integrated RL**: Reinforcement learning with reward signals based on answer quality

### Operational Modes
- **Interactive Mode**: Real-time question answering with conversation management
- **Batch Mode**: Process multiple questions from file
- **Training Mode**: Run the complete training pipeline
- **Demo Mode**: Demonstration with sample pharmacy questions

## 📋 Requirements

```
torch>=2.0.0
transformers>=4.35.0
accelerate>=0.20.0
datasets>=2.14.0
peft>=0.5.0
trl>=0.7.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
flask>=2.3.0
flask-cors>=4.0.0
requests>=2.31.0
tqdm>=4.65.0
wandb>=0.15.0
tensorboard>=2.13.0
evaluate>=0.4.0
rouge-score>=0.1.2
nltk>=3.8.0
```

## 🚀 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd pharmacy_llm_agent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure you have sufficient GPU memory (recommended: 8GB+ VRAM for Qwen3-4B)

## 💻 Usage

### Interactive Mode (Default)
```bash
python src/main.py --mode interactive
```

This starts an interactive session where you can ask pharmacy questions:
```
🔍 Your pharmacy question: What are the side effects of Metformin?
```

### Demo Mode
```bash
python src/main.py --mode demo
```

Runs the agent on predefined sample questions to demonstrate capabilities.

### Batch Processing
```bash
python src/main.py --mode batch --questions questions.txt --output results.json
```

Process multiple questions from a file and save results to JSON.

### Training Mode
```bash
python src/main.py --mode training --config training_config.json
```

Run the complete training pipeline with custom configuration.

### Using a Custom Trained Model
```bash
python src/main.py --mode interactive --model ./models/pharmacy_agent/rl
```

## 🧪 Example Usage

### Basic Drug Information Query
```
🔍 Your pharmacy question: What are the side effects of Metformin?

🤔 Thinking and gathering information...

💊 Answer:
**Drug Information for Metformin**

**Side Effects:**
- Common: Nausea, Diarrhea, Stomach upset, Metallic taste, Loss of appetite
- Serious: Lactic acidosis (rare), Vitamin B12 deficiency with long-term use
- Frequency: GI side effects occur in 20-30% of patients initially

**Important Notes:**
- Most side effects are gastrointestinal and often improve with time
- Take with meals to reduce stomach upset
- Monitor for signs of lactic acidosis (rare but serious)
- Regular B12 monitoring recommended for long-term use
```

### Drug Interaction Check
```
🔍 Your pharmacy question: Can I take Metformin and Lisinopril together?

💊 Answer:
**Drug Interaction: Metformin and Lisinopril**

**Severity:** Moderate
**Mechanism:** Both drugs can affect kidney function
**Clinical Effect:** Increased risk of lactic acidosis in patients with kidney impairment
**Management:** Monitor kidney function closely, especially in elderly patients

**Recommendation:** This combination is generally safe but requires monitoring of kidney function, particularly in elderly patients or those with existing kidney issues.
```

## 🏋️ Training

The training pipeline implements the ToolTrain framework with two stages:

### 1. Rejection-sampled Supervised Fine-tuning (SFT)
- Generates multiple trajectories for each pharmacy question
- Filters high-quality trajectories based on answer correctness
- Fine-tunes the model on successful tool-use patterns

### 2. Tool-integrated Reinforcement Learning (RL)
- Uses reward signals based on answer quality (nDCG-like scoring)
- Optimizes tool-calling strategies through trial and error
- Improves generalization to novel pharmacy questions

### Training Configuration
```json
{
  "model_name": "Qwen/Qwen3-4B-Instruct",
  "output_dir": "./models/pharmacy_agent",
  "sft_epochs": 3,
  "rl_epochs": 1,
  "batch_size": 4,
  "learning_rate": 5e-5,
  "num_trajectories_per_question": 5,
  "min_trajectory_quality": 0.5
}
```

## 📊 Knowledge Base

The system includes a comprehensive pharmaceutical knowledge base simulator with:

- **Drug Information**: 5+ drugs with detailed information including:
  - Uses and indications
  - Side effects (common and serious)
  - Dosage guidelines
  - Contraindications and warnings
  - Pregnancy categories

- **Drug Interactions**: Documented interactions with severity levels and management recommendations

- **Condition Treatments**: Treatment protocols for common conditions like hypertension, diabetes, and hypercholesterolemia

- **Dosage Adjustments**: Guidelines for special populations (elderly, renal/hepatic impairment)

## 🔧 Architecture Details

### Agent Workflow
1. **Initial Thought**: LLM analyzes the pharmacy question
2. **Tool Invocation**: Selects and calls appropriate pharmacy tools
3. **Context Retrieval**: Tools return relevant pharmaceutical information
4. **Iterative Reasoning**: LLM processes information and may call additional tools
5. **Exit and Answer**: Synthesizes information into comprehensive answer

### Tool Integration
- Tools are designed to be simple, well-defined, and efficient
- Each tool provides specific pharmaceutical data access
- Tool calls are logged and tracked for analysis
- Validation ensures proper tool usage

## 🎯 Evaluation

The system evaluates trajectory quality using:
- **Coverage Score**: How well the answer covers key information points
- **Tool Usage Score**: Appropriateness of tool selection and usage
- **Answer Quality**: Comprehensiveness and accuracy of final answers

## ⚠️ Important Notes

### Safety and Limitations
- This system is for educational and research purposes
- Always consult healthcare professionals for medical advice
- The knowledge base is simulated and may not reflect current clinical guidelines
- Responses should be verified against authoritative pharmaceutical sources

### System Requirements
- **GPU Memory**: 8GB+ VRAM recommended for optimal performance
- **RAM**: 16GB+ system RAM
- **Storage**: 10GB+ for model and data storage

### Model Loading
The system automatically detects available hardware:
- CUDA GPU (preferred)
- Apple Silicon MPS
- CPU fallback

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Based on the ToolTrain framework from the research paper "ToolTrain: Tool-integrated Reinforcement Learning for Repo Deep Search"
- Uses the Qwen3-4B model from Alibaba Cloud
- Inspired by advances in tool-augmented language models

## 📞 Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the documentation
- Review the example usage patterns

---

**Disclaimer**: This system is for educational and research purposes only. Always consult qualified healthcare professionals for medical advice and drug information.

