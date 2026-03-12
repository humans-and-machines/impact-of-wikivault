"""
Simple Atomic Fact Extractor for Wikipedia Articles

Extracts atomic facts from text one sentence at a time.
"""

import re
import json
import os
from typing import List, Dict
import nltk
from nltk.tokenize import sent_tokenize
from openai import AzureOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

# Azure OpenAI client setup
def get_azure_client():
    """Create and return Azure OpenAI client."""
    api_key = os.getenv("AZURE_OPENAI_KEY")
    azure_endpoint = os.getenv("AZURE_ENDPOINT")
    
    if not api_key:
        raise RuntimeError("AZURE_OPENAI_KEY not found in environment")
    if not azure_endpoint:
        raise RuntimeError("AZURE_ENDPOINT not found in environment")
    
    client = AzureOpenAI(
        api_version="2024-12-01-preview",
        azure_endpoint=azure_endpoint,
        api_key=api_key,
    )
    return client


# Prompt for atomic fact extraction
ATOMIC_FACT_PROMPT = """You are extracting atomic factual statements from a Wikipedia article.

Instructions:
- Break the given sentence into independent atomic facts
- Each fact should be a single, standalone, verifiable piece of information
- Separate modifiers and qualifiers into distinct facts
  Example: "Apple is slightly red" → ["Apple is red", "The apple's red color is slight"]
  Example: "Large sweet apples" → ["Apple is large", "Apple is sweet"]
- Remove uncertain language but keep the core fact
  Example: "usually blue" → "blue" (note: if uncertainty is key information, make it a separate fact)
- Use the context paragraph to resolve any ambiguous references
- **CRITICAL**: Keep facts in the EXACT SAME language as the input sentence
  - If input is English, output MUST be English
  - If input is Korean, output MUST be Korean
  - DO NOT translate to any other language
- Output ONLY a JSON array of strings

Language: {language}
Context paragraph:
{paragraph}

Sentence to decompose:
{sentence}

Output format: ["fact1", "fact2", ...]
"""


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_paragraphs(text: str) -> List[str]:
    """Split text into paragraphs by blank lines."""
    text = normalize_whitespace(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return paragraphs


def split_into_sentences(paragraph: str) -> List[str]:
    """Split paragraph into sentences using NLTK."""
    sentences = sent_tokenize(paragraph)
    return [s.strip() for s in sentences if s.strip()]


def extract_facts_from_sentence(sentence: str, paragraph_context: str, lang: str = "en", model: str = None) -> List[str]:
    """
    Extract atomic facts from a single sentence using LLM.
    
    Args:
        sentence: The sentence to decompose
        paragraph_context: The full paragraph for context
        lang: Language code (en/ko)
        model: Model deployment name (if None, uses FOUNDRY_MODEL from env)
    
    Returns:
        List of atomic fact strings
    """
    client = get_azure_client()
    if model is None:
        model = os.getenv("FOUNDRY_MODEL", "gpt-5.1-chat")
    
    # Map language code to full name
    language_name = "English" if lang == "en" else "Korean" if lang == "ko" else lang
    
    prompt = ATOMIC_FACT_PROMPT.format(
        language=language_name,
        paragraph=paragraph_context,
        sentence=sentence
    )
    
    # Call Azure OpenAI
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        # Parse response
        content = response.choices[0].message.content
        if content is None:
            return []
        
        response_text = content.strip()
        
        # Try to parse as JSON array
        try:
            facts = json.loads(response_text)
            if isinstance(facts, list):
                return [str(f).strip() for f in facts if str(f).strip()]
        except json.JSONDecodeError:
            pass
    except Exception as e:
        print(f"      Warning: LLM call failed - {e}")
        return []
    
    # Fallback: extract JSON array from text if wrapped in markdown
    json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
    if json_match:
        try:
            facts = json.loads(json_match.group(0))
            if isinstance(facts, list):
                return [str(f).strip() for f in facts if str(f).strip()]
        except json.JSONDecodeError:
            pass
    
    # If all else fails, return response as single fact
    return [response_text] if response_text else []


def extract_atomic_facts(article_text: str, lang: str = "en", model: str = None) -> List[Dict]:
    """
    Extract atomic facts from entire article text.
    
    Args:
        article_text: Full Wikipedia article text
        lang: Language code (en/ko)
        model: Model deployment name (optional)
    
    Returns:
        List of fact dictionaries with metadata:
        [
            {
                "fact_id": "p0_s0_f0",
                "paragraph_idx": 0,
                "sentence_idx": 0,
                "fact_idx": 0,
                "sentence": "...",
                "fact": "...",
                "paragraph_context": "..."
            },
            ...
        ]
    """
    all_facts = []
    
    # Split into paragraphs
    paragraphs = split_into_paragraphs(article_text)
    
    # Process each paragraph
    for para_idx, paragraph in enumerate(paragraphs):
        # Split into sentences
        sentences = split_into_sentences(paragraph)
        
        # Process each sentence
        for sent_idx, sentence in enumerate(sentences):
            # Extract facts from this sentence
            facts = extract_facts_from_sentence(sentence, paragraph, lang, model)
            
            # Add metadata to each fact
            for fact_idx, fact in enumerate(facts):
                fact_id = f"p{para_idx}_s{sent_idx}_f{fact_idx}"
                
                all_facts.append({
                    "fact_id": fact_id,
                    "paragraph_idx": para_idx,
                    "sentence_idx": sent_idx,
                    "fact_idx": fact_idx,
                    "sentence": sentence,
                    "fact": fact,
                    "paragraph_context": paragraph
                })
    
    return all_facts


if __name__ == "__main__":
    # Simple test
    test_text = """A kelpie, or water kelpie (Scottish Gaelic: each-uisge), is a mythical shape-shifting spirit inhabiting lochs in Scottish folklore. They also inhabit meres and streams in Yorkshire (Jórvik) [1] mythology. Legends of these shape-shifting water-horses, under various names, spread across the British Isles, appearing in the Northern Isles, Irish, Manx, Northern English, and Welsh folklore. It is usually described as a grey or white[2] horse-like creature, able to adopt human form. Some accounts state that the kelpie retains its hooves when appearing as a human, leading to its association with the Christian idea of Satan as alluded to by Robert Burns in his 1786 poem "Address to the Devil".

Almost every sizeable body of water in Scotland has an associated kelpie story, but the most extensively reported is that of Loch Ness. The kelpie has counterparts across the world, such as the Germanic nixie, the wihwin of Central America and the Australian bunyip. The origins of narratives about the creature are unclear, but the practical purposes of keeping children away from dangerous stretches of water and warning young women to be wary of handsome strangers has been noted in secondary literature.

Kelpies have been portrayed in their various forms in art and literature, including two 30-metre-high (100 ft) steel sculptures in Falkirk, The Kelpies, completed in October 2013."""
    
    print("Extracting atomic facts...")
    facts = extract_atomic_facts(test_text, lang="en")
    
    print(f"\nExtracted {len(facts)} facts:")
    for fact in facts:
        print(f"  [{fact['fact_id']}] {fact['fact']}")
