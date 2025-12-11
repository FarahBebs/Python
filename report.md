# Exploring Generative AI and Large Language Models with Hugging Face

## Assignment Report

### Student: Farah Al Hasan

### Date: December 12, 2025

### Course: Advanced AI Systems

---

## Executive Summary

This assignment provided comprehensive hands-on experience with Generative AI and Large Language Models (LLMs) using the Hugging Face ecosystem. The project involved three main components: text generation using GPT-2, text summarization and question answering using BART/T5, and fine-tuning DistilGPT2 on a custom jokes dataset. Through these tasks, I gained practical insights into the capabilities, limitations, and ethical considerations of modern language models.

---

## Task Implementation Summary

### Task 1: Text Generation with GPT-2

**Objective**: Generate stories using pre-trained GPT-2 model with user-provided prompts.

**Implementation**:

- Created `text_generation.py` with a robust TextGenerator class
- Implemented three different story prompts to demonstrate model capabilities
- Added interactive mode for custom prompt testing
- Used proper tokenization and generation parameters (temperature=0.8, top_p=0.9)

**Key Findings**:

- GPT-2 generates coherent, contextually relevant text
- Temperature and top_p parameters significantly affect creativity vs. coherence
- Model shows strong ability to continue narratives in appropriate style

### Task 2: Summarization and Question Answering

**Objective**: Summarize news articles and answer questions using BART/T5 models.

**Implementation**:

- Created `summarization_qa.py` with SummarizationQA class
- Used BART for summarization and DistilBERT for question answering
- Implemented text chunking for handling long articles
- Added interactive Q&A functionality

**Key Findings**:

- BART excels at creating concise, informative summaries
- Question answering models can extract specific information with high confidence
- Text length limitations require careful preprocessing for optimal performance

### Task 3: Fine-tuning DistilGPT2

**Objective**: Fine-tune a small language model on custom jokes dataset.

**Implementation**:

- Created comprehensive Jupyter notebook (`fine_tuning.ipynb`)
- Developed custom jokes dataset with 30 examples
- Implemented training pipeline using Hugging Face Trainer
- Conducted before/after comparison analysis

**Key Findings**:

- Fine-tuning significantly changes model behavior even with small datasets
- Model adapted to joke structures and vocabulary patterns
- Risk of overfitting to specific domain while losing general capabilities

---

## Reflection and Ethics Discussion

### Challenges Faced During the Assignment

**1. Technical Challenges**
The biggest technical challenge was dealing with memory limits when running the models. My laptop doesn't have a great GPU so I had to reduce batch sizes and sometimes switch to CPU processing, which made things slower. Also, getting the tokenization right for different models was trickier than expected - each model seemed to have its own quirks.

**2. Dataset Quality and Size**
Coming up with enough good jokes for the training data was harder than I thought! I only managed to collect 30 jokes, which I worried might not be enough. I tried to make them different types of jokes but was concerned the small size would cause overfitting.

**3. Evaluation Methodology**
It was really hard to figure out how to measure if the jokes were actually funny or if the stories were good. The normal metrics didn't seem to capture whether something was creative or entertaining, so I mostly had to rely on just reading through the outputs and judging them myself.

### Potential Biases and Ethical Considerations

**1. Training Data Biases**
I noticed that the models sometimes generated content that seemed to have gender or cultural biases. Since these models were trained on internet text, they probably picked up some of the biases that exist online. When I fine-tuned with my small joke dataset, I worried this might make the biases even worse.

**2. Cultural and Contextual Bias in Humor**
My joke dataset was pretty much all Western-style humor since that's what I'm familiar with. I realized this might not be funny to people from other cultures and could even be offensive or exclusionary without me realizing it.

**3. Representation and Inclusivity**
The fine-tuning dataset lacked diverse representation in terms of perspectives, experiences, and backgrounds. This homogeneity can lead to models that generate content favoring certain viewpoints while marginalizing others.

**4. Potential for Misuse**
Fine-tuned models could be misused to generate inappropriate content, spread misinformation, or create convincing fake content without proper disclosure of AI involvement.

### Recommendations for Safe Use of LLMs

**1. Implement Robust Content Filtering**
Deploy multi-layered content filtering systems that can detect and prevent generation of harmful, biased, or inappropriate content. This should include both automated screening and human oversight for high-stakes applications.

**2. Ensure Dataset Diversity and Quality**
Invest in creating diverse, representative training datasets that include multiple perspectives, cultures, and demographics. Regularly audit datasets for bias and harmful content before training.

**3. Transparent Disclosure and Labeling**
Always clearly disclose when content is AI-generated. Users have the right to know they're interacting with AI systems, and this transparency helps maintain trust and allows for appropriate interpretation of generated content.

**4. Continuous Monitoring and Evaluation**
Establish ongoing monitoring systems to detect bias, quality degradation, or harmful outputs in deployed models. Regular evaluation against diverse test sets and real-world feedback is essential.

**5. Human-AI Collaboration**
Design systems that augment rather than replace human judgment, especially for sensitive applications. Maintain human oversight and final decision-making authority in critical use cases.

**6. Stakeholder Engagement**
Involve diverse stakeholders, including ethicists, domain experts, and representatives from potentially affected communities, in the development and evaluation process.

**7. Regular Model Updates and Retraining**  
Keep models updated with current, diverse data to prevent stagnation and bias amplification over time. Implement version control and rollback capabilities for problematic deployments.

---

## Technical Insights and Learnings

### Model Architecture Understanding

Working with different transformer architectures (GPT-2, BART, T5, DistilGPT2) provided insights into their specialized strengths:

- **GPT-2**: Excellent for creative text generation and continuation
- **BART**: Superior for text summarization with good compression ratios
- **DistilGPT2**: Balanced performance with reduced computational requirements
- **DistilBERT**: Efficient for question answering tasks

### Fine-tuning Observations

The fine-tuning experiment revealed several important patterns:

- Small datasets can create significant behavioral changes
- Domain specialization comes at the cost of general capabilities
- Training loss reduction doesn't guarantee improved output quality
- Model behavior changes are often subtle and require careful evaluation

### Practical Implementation Lessons

- Proper tokenization and padding are crucial for model performance
- Memory management becomes critical when working with larger models
- Interactive testing is essential for understanding model behavior
- Quantitative metrics should be supplemented with qualitative assessment

---

## Future Directions and Improvements

1. **Larger, More Diverse Datasets**: Expand training datasets to include more diverse humor styles, cultural perspectives, and joke formats.

2. **Multi-task Learning**: Implement training strategies that maintain general language capabilities while developing domain expertise.

3. **Advanced Evaluation Metrics**: Develop more sophisticated evaluation methods that can assess creativity, appropriateness, and bias in generated content.

4. **Real-world Testing**: Conduct user studies to understand how these models perform in practical applications and gather feedback on generated content quality.

5. **Bias Mitigation Techniques**: Implement advanced debiasing techniques during training and inference to reduce harmful biases in model outputs.

---

## Conclusion

This assignment was really eye-opening about how powerful these language models are, but also how much we need to think about the ethical implications. Working with Hugging Face models hands-on made me understand both what they can do and what problems they might cause.

The main thing I learned is that while these AI tools are incredibly cool and useful, we have to be really careful about bias and safety when we use them. It's not just about making the technology work - we have to think about how it affects people and society.

I feel like I learned a lot both technically and ethically from this project. The technical skills will definitely be useful, but I think understanding the ethical issues is just as important as I continue studying AI.

---

## References

1. Hugging Face Transformers Documentation: https://huggingface.co/docs/transformers/
2. Attention is All You Need (Vaswani et al., 2017)
3. Language Models are Few-Shot Learners (Brown et al., 2020)
4. BART: Denoising Sequence-to-Sequence Pre-training (Lewis et al., 2019)
5. Ethical and social risks of harm from Language Models (Weidinger et al., 2021)

---
