"""
Text Generation using Hugging Face Transformers
Task 1: Generate stories based on user-provided prompts using GPT-2
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, pipeline
import warnings
warnings.filterwarnings("ignore")


class TextGenerator:
    def __init__(self, model_name="gpt2"):
        """
        Initialize the text generator with a pre-trained model
        Args:
            model_name (str): Name of the model to use (default: "gpt2")
        """
        print(f"Loading model: {model_name}")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)

        # Add padding token
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Set device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        print(f"Model loaded successfully on {self.device}")

    def generate_story(self, prompt, max_length=200, temperature=0.8, top_p=0.9, num_return_sequences=1):
        """
        Generate a story based on the given prompt
        Args:
            prompt (str): The starting prompt for story generation
            max_length (int): Maximum length of generated text
            temperature (float): Controls randomness (0.1-1.0)
            top_p (float): Controls diversity via nucleus sampling
            num_return_sequences (int): Number of stories to generate
        Returns:
            list: Generated stories
        """
        print(f"\nGenerating story for prompt: '{prompt}'")

        # Encode the prompt
        input_ids = self.tokenizer.encode(
            prompt, return_tensors="pt").to(self.device)

        # Generate text
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.eos_token_id,
                do_sample=True,
                repetition_penalty=1.1
            )

        # Decode and return the generated stories
        stories = []
        for i, output in enumerate(outputs):
            story = self.tokenizer.decode(output, skip_special_tokens=True)
            stories.append(story)

        return stories


def main():
    """Main function to demonstrate text generation with different prompts"""

    # Initialize the text generator
    generator = TextGenerator()

    # Define three different prompts
    prompts = [
        "In a world where artificial intelligence has become sentient,",
        "The old lighthouse keeper discovered something extraordinary in the basement:",
        "As the spaceship landed on the mysterious planet, the crew realized"
    ]

    print("="*60)
    print("TEXT GENERATION DEMO")
    print("="*60)

    # Generate stories for each prompt
    for i, prompt in enumerate(prompts, 1):
        print(f"\n{'='*20} PROMPT {i} {'='*20}")
        print(f"Prompt: {prompt}")
        print("-"*50)

        # Generate story
        stories = generator.generate_story(
            prompt=prompt,
            max_length=150,
            temperature=0.8,
            top_p=0.9
        )

        for j, story in enumerate(stories, 1):
            print(f"\nGenerated Story {j}:")
            print(story)
            print("-"*50)

    # Interactive mode
    print(f"\n{'='*20} TRY YOUR OWN PROMPTS {'='*20}")
    while True:
        user_prompt = input("\nEnter a prompt (or 'quit' to exit): ")
        if user_prompt.lower() == 'quit':
            break

        stories = generator.generate_story(
            prompt=user_prompt,
            max_length=200,
            temperature=0.8
        )

        print(f"\nResult:")
        print(stories[0])
        print("-"*50)


if __name__ == "__main__":
    main()
