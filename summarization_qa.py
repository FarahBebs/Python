"""
Summarization and Question Answering using Hugging Face Transformers
Task 2: Summarize news articles and answer questions using BART/T5 models
"""

from transformers import pipeline, BartForConditionalGeneration, BartTokenizer
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import warnings
warnings.filterwarnings("ignore")


class SummarizationQA:
    def __init__(self):
        """Initialize the summarization and QA models"""
        print("Loading models...")

        # Initialize summarization pipeline with BART
        self.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )

        # Initialize QA pipeline
        self.qa_pipeline = pipeline(
            "question-answering",
            model="distilbert-base-cased-distilled-squad",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )

        print("Models loaded successfully!")

    def summarize_text(self, text, max_length=130, min_length=30):
        """
        Summarize the given text using BART
        Args:
            text (str): Text to summarize
            max_length (int): Maximum length of summary
            min_length (int): Minimum length of summary
        Returns:
            str: Summarized text
        """
        try:
            # Split long text into chunks if necessary
            max_chunk_length = 1024  # BART's max input length

            if len(text) > max_chunk_length:
                # Split text into chunks
                chunks = [text[i:i+max_chunk_length]
                          for i in range(0, len(text), max_chunk_length)]
                summaries = []

                for chunk in chunks:
                    summary = self.summarizer(
                        chunk,
                        max_length=max_length//len(chunks),
                        min_length=min_length//len(chunks),
                        do_sample=False
                    )
                    summaries.append(summary[0]['summary_text'])

                # Combine chunk summaries
                combined_summary = " ".join(summaries)

                # Summarize the combined summary if it's still too long
                if len(combined_summary) > max_chunk_length:
                    final_summary = self.summarizer(
                        combined_summary,
                        max_length=max_length,
                        min_length=min_length,
                        do_sample=False
                    )
                    return final_summary[0]['summary_text']
                else:
                    return combined_summary
            else:
                summary = self.summarizer(
                    text,
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False
                )
                return summary[0]['summary_text']

        except Exception as e:
            print(f"Error in summarization: {e}")
            return "Unable to generate summary due to text length or content issues."

    def answer_question(self, context, question):
        """
        Answer a question based on the given context
        Args:
            context (str): Context text
            question (str): Question to answer
        Returns:
            dict: Answer with confidence score
        """
        try:
            result = self.qa_pipeline(question=question, context=context)
            return {
                'answer': result['answer'],
                'confidence': result['score'],
                'start': result['start'],
                'end': result['end']
            }
        except Exception as e:
            print(f"Error in question answering: {e}")
            return {
                'answer': "Unable to answer the question",
                'confidence': 0.0,
                'start': 0,
                'end': 0
            }


def load_article_from_file(filename):
    """Load article text from a file"""
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            return file.read().strip()
    except FileNotFoundError:
        print(f"File {filename} not found. Using sample article instead.")
        return get_sample_article()


def get_sample_article():
    """Return a sample news article"""
    return """
    Artificial Intelligence Revolution in Healthcare: A New Era of Medical Diagnosis
    
    The integration of artificial intelligence (AI) in healthcare has reached unprecedented levels, 
    revolutionizing how medical professionals diagnose and treat patients. Recent studies show that 
    AI-powered diagnostic tools can now identify diseases with accuracy rates exceeding 95%, 
    surpassing traditional diagnostic methods in many cases.
    
    Dr. Sarah Chen, leading researcher at the Institute of Medical AI, explains that machine learning 
    algorithms trained on millions of medical images can detect early signs of cancer, heart disease, 
    and neurological disorders that might be missed by human experts. "We're seeing AI systems that 
    can analyze CT scans, MRIs, and X-rays in seconds, providing instant feedback to doctors," 
    she noted during a recent conference.
    
    The technology is particularly promising in radiology, where AI can process medical images 
    24/7 without fatigue. Hospitals implementing these systems report a 40% reduction in diagnostic 
    time and a 25% increase in early disease detection rates. However, experts emphasize that AI 
    is meant to assist, not replace, human medical professionals.
    
    Privacy and data security remain significant concerns. Healthcare institutions must ensure that 
    patient data used to train AI models is properly anonymized and protected. Regulatory bodies 
    are working on comprehensive guidelines for AI implementation in medical settings.
    
    The economic impact is substantial, with the global AI in healthcare market projected to reach 
    $102 billion by 2028. Major tech companies and startups are investing heavily in developing 
    more sophisticated diagnostic tools, promising a future where AI-assisted healthcare becomes 
    the standard of care.
    
    Despite the promising developments, challenges remain. Medical professionals need extensive 
    training to effectively use AI tools, and there are concerns about over-reliance on automated 
    systems. The medical community continues to debate the optimal balance between AI assistance 
    and human expertise in patient care.
    """


def main():
    """Main function to demonstrate summarization and QA"""

    # Initialize the model
    model = SummarizationQA()

    print("="*70)
    print("SUMMARIZATION AND QUESTION ANSWERING DEMO")
    print("="*70)

    # Load article (try to load from file, fall back to sample)
    article_file = "news_article.txt"
    article_text = load_article_from_file(article_file)

    print(f"\nOriginal Article ({len(article_text)} characters):")
    print("-" * 50)
    print(article_text)

    # Generate summary
    print(f"\n{'='*20} SUMMARIZATION {'='*20}")
    summary = model.summarize_text(article_text)
    print(f"\nSummary ({len(summary)} characters):")
    print("-" * 30)
    print(summary)

    # Question answering
    print(f"\n{'='*20} QUESTION ANSWERING {'='*20}")

    questions = [
        "What is the accuracy rate of AI-powered diagnostic tools?",
        "Who is Dr. Sarah Chen?",
        "What is the projected market value of AI in healthcare by 2028?",
        "What are the main concerns about AI in healthcare?"
    ]

    for i, question in enumerate(questions, 1):
        print(f"\nQuestion {i}: {question}")
        answer = model.answer_question(article_text, question)
        print(f"Answer: {answer['answer']}")
        print(f"Confidence: {answer['confidence']:.3f}")
        print("-" * 50)

    # Interactive Q&A
    print(f"\n{'='*20} ASK YOUR OWN QUESTIONS {'='*20}")
    print("Ask questions about the article (type 'quit' to exit):")

    while True:
        user_question = input("\nQuestion: ")
        if user_question.lower() == 'quit':
            break

        answer = model.answer_question(article_text, user_question)
        print(f"Answer: {answer['answer']}")
        print(f"Confidence: {answer['confidence']:.3f}")


if __name__ == "__main__":
    main()
