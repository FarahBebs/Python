# Exploring Generative AI and Large Language Models with Hugging Face

## Assignment Submission

This contains my implementation for the Hugging Face assignment covering text generation, summarization, question answering, and model fine-tuning.

## Project Structure

```
python/
├── text_generation.py          # Task 1: Text Generation with GPT-2
├── summarization_qa.py         # Task 2: Summarization and Q&A
├── fine_tuning.ipynb          # Task 3: Fine-tuning DistilGPT2
├── news_article.txt           # Sample news article for summarization
├── requirements.txt           # Python dependencies
├── report.md                  # Comprehensive assignment report
└── README.md                  # This file
```

## What I Learned

Through this assignment, I:

- Learned about LLMs like GPT, BERT, and T5
- Used pre-trained models for different NLP tasks
- Fine-tuned a small model on my own dataset
- Thought about ethical issues with AI

## Installation and Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager
- At least 8GB RAM (16GB recommended)
- Optional: CUDA-compatible GPU for faster processing

### Step 1: Download the Files

```bash
# Navigate to the project folder
cd python
```

### Step 2: Install Dependencies

```bash
# Install required packages
pip install -r requirements.txt

# Alternative: Install manually
pip install torch transformers datasets accelerate numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Step 3: Verify Installation

```python
python -c "import torch, transformers; print('Setup successful!')"
```

## Running the Scripts

### Task 1: Text Generation

```bash
python text_generation.py
```

**What it does:**

- Loads pre-trained GPT-2 model
- Generates stories from 3 predefined prompts
- Offers interactive mode for custom prompts
- Demonstrates different generation parameters

**Expected output:**

- Generated stories for each prompt
- Interactive prompt interface
- Sample outputs showcasing model creativity

---

### Task 2: Summarization and Question Answering

```bash
python summarization_qa.py
```

**What it does:**

- Loads BART model for summarization
- Loads DistilBERT model for Q&A
- Summarizes the provided news article
- Answers predefined questions about the article
- Offers interactive Q&A mode

**Expected output:**

- Article summary (significantly shorter than original)
- Answers to sample questions with confidence scores
- Interactive question answering session

---

### Task 3: Fine-tuning (Jupyter Notebook)

```bash
# Start Jupyter Notebook
jupyter notebook

# Open fine_tuning.ipynb in the browser
```

**Or run in JupyterLab:**

```bash
jupyter lab
```

**What it does:**

- Demonstrates complete fine-tuning pipeline
- Compares before/after model behavior
- Analyzes bias and ethical considerations
- Provides comprehensive evaluation metrics

**Expected outputs:**

- Model comparison visualizations
- Training loss curves
- Behavioral analysis reports
- Ethical considerations discussion

## 📋 Detailed Task Descriptions

### Task 1: Text Generation

**Objective:** Generate creative stories using GPT-2

**Key Features:**

- Clean, object-oriented implementation
- Multiple generation strategies
- Temperature and top_p parameter control
- Interactive user input mode
- Error handling and memory management

**Sample Prompts:**

1. "In a world where artificial intelligence has become sentient,"
2. "The old lighthouse keeper discovered something extraordinary in the basement:"
3. "As the spaceship landed on the mysterious planet, the crew realized"

### Task 2: Summarization and Q&A

**Objective:** Process and understand text using BART and DistilBERT

**Key Features:**

- Automatic text chunking for long articles
- High-quality summarization with BART
- Accurate question answering with confidence scores
- Interactive Q&A session
- Sample news article included

**Sample Questions:**

- "What is the accuracy rate of AI-powered diagnostic tools?"
- "Who is Dr. Sarah Chen?"
- "What are the main concerns about AI in healthcare?"

### Task 3: Fine-tuning

**Objective:** Adapt DistilGPT2 for joke generation

**Key Features:**

- Complete fine-tuning pipeline
- Custom jokes dataset (30+ examples)
- Before/after comparison analysis
- Bias detection and ethical analysis
- Comprehensive evaluation metrics
- Behavioral change documentation

## Expected Results

### Text Generation Results

The GPT-2 model should generate coherent, creative stories that:

- Continue the narrative naturally
- Maintain consistent tone and style
- Show creativity within reasonable bounds
- Respond well to parameter adjustments

### Summarization Results

The BART model should produce summaries that:

- Capture key information from the original article
- Are significantly shorter (typically 20-30% of original length)
- Maintain factual accuracy
- Read naturally and coherently

### Q&A Results

The DistilBERT model should:

- Answer questions accurately when information is available
- Provide confidence scores for reliability assessment
- Handle various question types (factual, inferential)
- Gracefully handle unanswerable questions

### Fine-tuning Results

The fine-tuned DistilGPT2 should show:

- Improved joke structure understanding
- Better adherence to humor patterns
- Increased use of joke-related vocabulary
- Some domain specialization (with trade-offs)

## Troubleshooting

### Common Issues and Solutions

**1. Memory Errors**

```
Error: CUDA out of memory / RuntimeError: out of memory
```

**Solution:**

- Reduce batch size in fine-tuning
- Use CPU instead of GPU: Set `device=-1` in pipeline calls
- Close other memory-intensive applications

**2. Model Loading Issues**

```
Error: Unable to load model / Connection timeout
```

**Solution:**

- Check internet connection
- Try loading different model checkpoints
- Clear Hugging Face cache: `rm -rf ~/.cache/huggingface/`

**3. Package Version Conflicts**

```
Error: ImportError / AttributeError
```

**Solution:**

- Update all packages: `pip install --upgrade -r requirements.txt`
- Create fresh virtual environment
- Check Python version compatibility

**4. Jupyter Notebook Issues**

```
Error: Kernel dead / Module not found
```

**Solution:**

- Install Jupyter in the same environment as other packages
- Restart kernel: Kernel → Restart
- Check that all packages are installed in the correct environment

## Performance Notes

### System Requirements

- **Minimum:** 8GB RAM, CPU-only processing
- **Recommended:** 16GB+ RAM, NVIDIA GPU with 6GB+ VRAM
- **Optimal:** 32GB RAM, NVIDIA RTX series GPU

### Processing Times (Approximate)

- **Text Generation:** 2-10 seconds per prompt (CPU), <1 second (GPU)
- **Summarization:** 5-15 seconds per article (CPU), 1-3 seconds (GPU)
- **Fine-tuning:** 5-15 minutes (CPU), 2-5 minutes (GPU)

## 🔬 Educational Value

This assignment provides hands-on experience with:

**Technical Skills:**

- Hugging Face Transformers library
- PyTorch model manipulation
- Natural language processing pipelines
- Model fine-tuning techniques
- Data preprocessing and tokenization

**Analytical Skills:**

- Model performance evaluation
- Bias detection and analysis
- Comparative analysis techniques
- Quantitative and qualitative assessment

**Ethical Awareness:**

- AI bias implications
- Responsible AI development
- Ethical considerations in NLP
- Societal impact assessment

## Assignment Deliverables Checklist

- **text_generation.py** - Complete text generation implementation
- **summarization_qa.py** - Summarization and Q&A implementation
- **fine_tuning.ipynb** - Comprehensive fine-tuning notebook
- **news_article.txt** - Sample input for summarization
- **requirements.txt** - All necessary dependencies
- **report.md** - Detailed assignment report with reflection
- **README.md** - Complete setup and execution instructions

## Additional Resources

### Documentation

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Datasets Library](https://huggingface.co/docs/datasets/)

### Tutorials

- [Fine-tuning Guide](https://huggingface.co/docs/transformers/training)
- [Text Generation Tutorial](https://huggingface.co/blog/how-to-generate)
- [Evaluation Best Practices](https://huggingface.co/docs/transformers/perplexity)

### Papers

- "Attention Is All You Need" (Transformer Architecture)
- "Language Models are Few-Shot Learners" (GPT-3 Paper)
- "BART: Denoising Sequence-to-Sequence Pre-training"

## Tips for Success

1. **Start Early:** Allow time for model downloads and potential troubleshooting
2. **Monitor Resources:** Keep an eye on memory usage during execution
3. **Experiment:** Try different parameters to understand model behavior
4. **Document:** Take notes on interesting findings and challenges
5. **Think Ethically:** Consider implications of generated content throughout

## Support

If you encounter issues:

1. Check this README for troubleshooting steps
2. Verify all dependencies are correctly installed
3. Ensure sufficient system resources are available
4. Review error messages carefully for specific guidance
5. Check Hugging Face documentation for model-specific issues

---
