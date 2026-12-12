
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import sentencepiece as spm
from datasets import load_dataset


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1] #this is the root path of the project folder 


#this is the path where the processed corpus that will be used for tokenization training be used
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "tokenizer_corpus.txt" 

#we will store the trained tokenizer in this path
TOKENIZER_DIR = PROJECT_ROOT / "tokenizer" / "models"

#this is just the name of our tokenizer model
MODEL_PREFIX = TOKENIZER_DIR / "english_nepali_bpe"


# Tokenizer configuration
VOCAB_SIZE = 8000

#creating the corpus from the training data of our parallel corpus for tokenization
def prepare_corpus():
    """
    Load the parallel dataset and create a shared
    English-Nepali text corpus for SentencePiece.
    """

    print("Loading dataset...")

    dataset = load_dataset("Titung/nepali-english-parallel")

    train_data = dataset["train"]

    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Preparing tokenizer corpus...")

    with open(CORPUS_PATH, "w", encoding="utf-8") as file:

        for sample in train_data:

            english = sample['en'].strip() # type: ignore
            nepali = sample['ne'].strip() # type: ignore

            if english:
                file.write(english + "\n")

            if nepali:
                file.write(nepali + "\n")

    print(f"Corpus saved: {CORPUS_PATH}")

#training the tokenizer using sentencepiece with bpe
def train_tokenizer():
    """
    Train a shared SentencePiece BPE tokenizer.
    """

    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)

    print("Training SentencePiece tokenizer...")

    spm.SentencePieceTrainer.train(
        input=str(CORPUS_PATH),
        model_prefix=str(MODEL_PREFIX),

        model_type="bpe",
        vocab_size=VOCAB_SIZE,

        character_coverage=0.9995,

        # Special token IDs
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,

        # Training settings
        shuffle_input_sentence=True,
        num_threads=4,
    )

    print("Tokenizer training completed!")
    print(f"Model: {MODEL_PREFIX}.model")
    print(f"Vocabulary: {MODEL_PREFIX}.vocab")


def main():
    prepare_corpus()
    train_tokenizer()


if __name__ == "__main__":
    main()
