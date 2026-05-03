import json
import subprocess
import os
import sys
from dotenv import load_dotenv

# Try to import litellm
try:
    import litellm
    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False

load_dotenv()

# Model from opencode models output
OPENCODE_MODEL = "github-copilot/claude-haiku-4.5"

# LiteLLM config from .env
LITELLM_MODEL = os.getenv("MODEL", "qwen/qwen3.5-9b")
if not LITELLM_MODEL.startswith("openai/"):
    LITELLM_MODEL = f"openai/{LITELLM_MODEL}"
os.environ["OPENAI_API_KEY"] = os.getenv("LITELLM_KEY", "")
os.environ["OPENAI_API_BASE"] = os.getenv("LITELLM_URL", "")

def parse_json_output(output):
    # Remove the header line if it exists (e.g., "> build · ...")
    lines = output.split("\n")
    while lines and (lines[0].startswith(">") or not lines[0].strip()):
        lines.pop(0)
    output = "\n".join(lines).strip()
        
    # Extract JSON from markdown if present
    if "```json" in output:
        output = output.split("```json")[1].split("```")[0].strip()
    elif "```" in output:
        output = output.split("```")[1].strip()
    
    # If output still has preamble/postamble, try to find the first { and last }
    start = output.find("{")
    end = output.rfind("}")
    if start != -1 and end != -1:
        output = output[start:end+1]
        
    try:
        return json.loads(output)
    except Exception:
        return None

def rephrase_batch_opencode(prompt):
    try:
        cmd = ["opencode", "run", "-m", OPENCODE_MODEL, prompt]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return parse_json_output(result.stdout)
    except Exception as e:
        print(f"Opencode failed: {e}")
        return None

def rephrase_batch_litellm(prompt):
    if not LITELLM_AVAILABLE:
        print("LiteLLM not installed.")
        return None
    
    try:
        print(f"Using LiteLLM with model {LITELLM_MODEL}...")
        response = litellm.completion(
            model=LITELLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        content = response.choices[0].message.content
        return parse_json_output(content)
    except Exception as e:
        print(f"LiteLLM failed: {e}")
        return None

def rephrase_batch(queries_batch, checklist):
    prompt = f"""
You are a medical information retrieval expert. 
Your task is to rephrase the following medical and nutritional science queries.
For each query, generate exactly 3 variations.

IMPORTANT CONTEXT:
1. Nutritional science and dietary impacts (e.g., specific foods like "veal", "broccoli", or "saturated fat") ARE considered medical entities for this project.
2. This is part of a software engineering pipeline for a RAG (Retrieval Augmented Generation) system.
3. If a query is very short (e.g., "pork"), rephrase it into different contexts relevant to health/nutrition while preserving the core entity.

STRICT VALIDATION RULES (from our REPHRASE_CHECKLIST.md):
{checklist}

INPUT QUERIES (JSON):
{json.dumps(queries_batch, indent=2)}

OUTPUT FORMAT:
Return ONLY a valid JSON object where keys are the query IDs and values are lists of 3 strings (the rephrased queries).
No conversational filler. No preamble. No code blocks. Just the JSON.
"""
    
    # Use litellm only as requested
    return rephrase_batch_litellm(prompt)

def main():
    if not os.path.exists("dataset/queries.json"):
        print("queries.json not found!")
        return

    with open("dataset/queries.json", "r") as f:
        queries = json.load(f)
        
    with open("REPHRASE_CHECKLIST.md", "r") as f:
        checklist = f.read()
        
    all_rephrased = {}
    if os.path.exists("dataset/rephrased_queries.json"):
        with open("dataset/rephrased_queries.json", "r") as f:
            all_rephrased = json.load(f)
            
    # Filter out already rephrased queries
    to_rephrase = [q for q in queries if q['id'] not in all_rephrased]
    
    if not to_rephrase:
        print("All queries already rephrased!")
        return

    print(f"Remaining queries to rephrase: {len(to_rephrase)}")
    
    # Use individual processing for maximum reliability
    for i, q in enumerate(to_rephrase):
        print(f"Processing query {i+1}/{len(to_rephrase)}: {q['id']} ({q['text']})...")
        rephrased_batch = rephrase_batch([q], checklist)
        
        if rephrased_batch:
            all_rephrased.update(rephrased_batch)
            # Periodic save
            with open("dataset/rephrased_queries.json", "w") as f:
                json.dump(all_rephrased, f, indent=2)
        else:
            print(f"Query {q['id']} failed both methods.")
        
    print(f"Final count of rephrased queries: {len(all_rephrased)}/{len(queries)}")

if __name__ == "__main__":
    main()
