import os, time, json, typing, requests
from dataclasses import dataclass

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("TOT_MODEL", "gpt-3.5-turbo") 
API_URL = "https://api.openai.com/v1/chat/completions"

GEN_SAMPLES = 4       # how many candidate thoughts to branch (generation)
EVAL_VOTES   = 3      # how many evaluation passes ("panel votes")
TOP_K        = 2      # how many candidates to keep after evaluation
TEMP         = 0.7
TOP_P        = 0.95

HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {OPENAI_API_KEY}" if OPENAI_API_KEY else "",
}

if not OPENAI_API_KEY:
    raise SystemExit("Please set OPENAI_API_KEY")

# --- Core helpers -------------------------------------------------------------

def chat(system: str, user: str, temperature: float = TEMP, top_p: float = TOP_P) -> str:
    payload = {
        "model": MODEL,
        "temperature": temperature,
        "top_p": top_p,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]
    }
    resp = requests.post(API_URL, headers=HEADERS, data=json.dumps(payload), timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()

def generate_candidates(system_prompt: str, gen_prompt: str, n: int) -> list[str]:
    """Ask the model to produce N distinct candidate 'thoughts' (plans/approaches)."""
    user = f"""Generate {n} DISTINCT candidate solutions/plans. 
Return ONLY a JSON array of strings (no extra text), where each string is one candidate.
---
Task:
{gen_prompt}
"""
    txt = chat(system_prompt, user)
    # Be robust to imperfect outputs:
    start = txt.find('['); end = txt.rfind(']')
    data = json.loads(txt[start:end+1]) if (start != -1 and end != -1) else [txt]
    return [c.strip() for c in data if isinstance(c, str) and c.strip()]

def _extract_numeric_scores(arr, n):
    """Return a list of n floats from model output 'arr' which may contain numbers or dicts."""
    out = []
    for i in range(min(len(arr), n)):
        v = arr[i]
        if isinstance(v, (int, float)):
            out.append(float(v))
        elif isinstance(v, dict):
            # try common keys
            for k in ("score", "Score", "rating", "value"):
                if k in v and isinstance(v[k], (int, float, str)):
                    try:
                        out.append(float(v[k]))
                        break
                    except Exception:
                        pass
            else:
                # no numeric field found; default mid-score
                out.append(5.0)
        elif isinstance(v, str):
            # try to parse numeric string
            try:
                out.append(float(v))
            except Exception:
                out.append(5.0)
        else:
            out.append(5.0)
    # pad if shorter
    while len(out) < n:
        out.append(5.0)
    return out[:n]

def evaluate_candidates(system_prompt: str, eval_prompt: str, candidates: list[str], voters: int) -> list[float]:
    """Get average score across multiple 'voters'. Expect JSON list of scores aligning with candidates."""
    scores = [0.0] * len(candidates)
    for _ in range(voters):
        # Give the voter all candidates and ask for numeric scores.
        cand_block = "\n".join([f"{i+1}. {c}" for i, c in enumerate(candidates)])
        user = f"""Evaluate the following candidates against the criteria.
Return ONLY a JSON array with one item per candidate.
Each item should be either a number (0–10) or an object like {{"id": <index>, "score": <number>}}.
---
Evaluation Criteria:
{eval_prompt}
---
Candidates:
{cand_block}
"""
        txt = chat(system_prompt, user, temperature=0.1)
        start = txt.find('['); end = txt.rfind(']')
        try:
            arr = json.loads(txt[start:end+1]) if (start != -1 and end != -1) else []
        except Exception:
            arr = []
        parsed = _extract_numeric_scores(arr, len(candidates))
        scores = [s + parsed[i] for i, s in enumerate(scores)]
    return [s / max(1, voters) for s in scores]

def select_topk(candidates: list[str], scores: list[float], k: int) -> list[str]:
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:max(1, k)]]

def finalize(system_prompt: str, final_prompt: str, selected: list[str]) -> str:
    """Ask model to produce a final detailed output based on best selected candidates."""
    sel_block = "\n\n---\n\n".join([f"Selected Candidate #{i+1}:\n{c}" for i, c in enumerate(selected)])
    user = f"""Use the selected candidate plan(s) below to produce the FINAL answer. 
Be concrete, structured, and complete as instructed. Avoid meta commentary.
---
{final_prompt}
---
Selected:
{sel_block}
"""
    return chat(system_prompt, user)

# --- CASE 1: Strategic Planning & Business -----------------------------------

def run_marketing_campaign():
    system = "You are a senior marketing strategist. You think in clear steps and avoid fluff."
    gen_prompt = (
        "Plan a 3-day marketing campaign for a new eco-friendly coffee shop in Brunei targeting young professionals. "
        "Generate 3 distinct high-level concepts (e.g., a viral challenge, an influencer collaboration, a pop-up event). "
        "For each candidate concept, include: (A) core idea, (B) key channels, (C) rough daily flow."
    )
    eval_prompt = (
        "Score each candidate on (1) audience-fit for Brunei young professionals, "
        "(2) eco-friendly brand coherence, (3) feasibility in 3 days, (4) likelihood of engagement. "
        "Equal weights. Return one 0-10 score per candidate."
    )
    final_prompt = (
        "From the selected candidate, produce a detailed day-by-day plan for Day 1, Day 2, Day 3 with objectives, "
        "content plan, channel plan, simple KPI targets, and required assets/team."
    )

    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)

def run_product_launch():
    system = "You are a pragmatic go-to-market (GTM) consultant."
    gen_prompt = (
        "Develop 3 different go-to-market approaches for a new AI-powered language learning app. "
        "Each approach must specify: (A) primary target segment(s), (B) key channels, "
        "(C) 3-month promotional timeline at a monthly granularity, (D) 3 key risks."
    )
    eval_prompt = (
        "Score on (1) clarity of ICP (ideal customer profile), (2) channel-channel fit, "
        "(3) 3-month timeline realism, (4) risk-awareness and mitigation potential. Return 0-10 per candidate."
    )
    final_prompt = (
        "Choose the best approach and write a concise GTM plan: ICP, messaging pillars, channel mix, monthly plan (M1-M3), "
        "budget split (percentages), key metrics, and risk→mitigation table."
    )

    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)

# --- CASE 2: Creative Writing & Content Generation ---------------------------

def run_short_story_outline():
    system = "You are an award-winning sci-fi editor."
    gen_prompt = (
        "Outline 3 distinct short-story plots about a detective in a futuristic city who must solve a crime where the only "
        "witness is an android. Include: Beginning, Rising Action, Climax with a twist, and Resolution. "
        "For each outline, propose a unique plot twist."
    )
    eval_prompt = (
        "Score for (1) originality of twist, (2) coherence of plot arc, (3) emotional stakes, (4) twist payoff. "
        "Return 0-10 per candidate."
    )
    final_prompt = (
        "Pick the best outline and expand into a 6-paragraph story synopsis, keeping the twist strong and plausible."
    )

    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)

def run_blog_post():
    system = "You are a results-driven writing coach."
    gen_prompt = (
        "Propose 4 different ordered lists of 'Top 5 Habits of Highly Productive People' where each list includes "
        "habit names only. Ensure the sets are distinct (no identical ordering)."
    )
    eval_prompt = (
        "Score for (1) breadth (cover different productivity levers), (2) practicality, (3) clarity of habit names, "
        "(4) general relevance for professionals. Return 0-10 per candidate."
    )
    final_prompt = (
        "Using the best list, write a ~500-word blog post titled 'The Top 5 Habits of Highly Productive People.' "
        "For each habit, include: a brief explanation and one actionable tip. Keep tone encouraging and actionable."
    )

    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)

# --- CASE 3: Logical Reasoning & Puzzles -------------------------------------

def run_logic_puzzle():
    system = "You are a meticulous logic reasoner. You check consistency carefully, avoid assumptions And never settle for wrong fact."
    gen_prompt = (
        "We have three colleagues: a doctor, a lawyer, and an engineer, named Alex, Ben, and Chloe. "
        "Facts: The lawyer is the oldest. Chloe is not the doctor. Alex is younger than the engineer. "
        "Produce 4 candidate assignments of (profession, relative ages: oldest/middle/youngest) for Alex, Ben, Chloe, "
        "each candidate MUST be consistent with all facts."
    )
    eval_prompt = (
        "Assign 0-10 scores based on strict logical consistency with all facts; if any fact is violated, score 0. "
        "If multiple are consistent, prefer those that minimize arbitrary assumptions."
    )
    final_prompt = (
        "From the best consistent candidate, explain the reasoning step-by-step, then state each person's profession "
        "and relative age (oldest/middle/youngest) clearly."
    )

    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)

def run_bee_hypotheses():
    system = "You are a scientific method coach."
    gen_prompt = (
        "Observation: Bees are declining in a specific agricultural region. "
        "Generate 3 distinct hypotheses to explain the decline. For each, propose a simple field experiment or study "
        "(independent variable, dependent variable/metric, control, rough procedure)."
    )
    eval_prompt = (
        "Score on (1) plausibility given common stressors, (2) clarity of causal mechanism, "
        "(3) feasibility of the proposed test with modest resources, (4) ability to isolate confounds. "
        "Return 0-10 per candidate."
    )
    final_prompt = (
        "Choose the most practical experiment and write a short protocol: objective, materials, sampling plan, steps, "
        "data to collect, and success criteria."
    )

    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)

# --- CASE 4: Code & Algorithm Generation -------------------------------------

def run_second_largest_function():
    system = "You are a senior Python engineer. Be precise and robust."
    gen_prompt = (
        "Propose 3 different approaches to implement a function second_largest(nums: list[int]) -> int | None "
        "that returns the second-largest integer in the list, or None if it doesn't exist. "
        "Consider duplicates, len < 2, and empty list. Summarize each approach (one pass vs sorting vs heap)."
    )
    eval_prompt = (
        "Score for (1) correctness across edge cases, (2) time/space efficiency, (3) simplicity/readability. "
        "Return 0-10 per candidate."
    )
    final_prompt = (
        "Using the best approach, produce the final Python function with docstring and 8-10 focused tests covering "
        "edge cases. Do not print explanations—only the code block."
    )

    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)

def run_most_frequent_algorithm():
    system = "You are an algorithms TA. Compare options honestly."
    gen_prompt = (
        "Design at least 2 approaches to find the most frequent element in a large dataset (array of items). "
        "At minimum: (A) Hash map counting, (B) Sorting-based. For each, analyze time and space complexity, "
        "and discuss behavior in a memory-constrained environment (e.g., streaming or external memory)."
    )
    eval_prompt = (
        "Score for (1) correctness, (2) asymptotic analysis quality, (3) practical guidance for low-memory scenarios. "
        "Return 0-10 per candidate."
    )
    final_prompt = (
        "Pick the preferred approach for a memory-constrained environment, justify briefly, then provide clear pseudocode."
    )

    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)

# --- Driver ------------------------------------------------------------------

def main():
    sections = [
        ("1A) Strategic Planning – 3-Day Marketing Campaign", run_marketing_campaign),
        ("1B) Strategic Planning – Product Launch Strategy",  run_product_launch),
        ("2A) Creative Writing – Short Story Outline",        run_short_story_outline),
        ("2B) Creative Writing – Blog Post",                  run_blog_post),
        ("3A) Logic – Profession/Age Puzzle",                 run_logic_puzzle),
        ("3B) Science – Bee Hypotheses",                      run_bee_hypotheses),
        ("4A) Code – Second Largest Function",                run_second_largest_function),
        ("4B) Algo – Most Frequent Element",                  run_most_frequent_algorithm),
    ]

    while True:
        print("\n=== Menu ===")
        for idx, (title, _) in enumerate(sections, 1):
            print(f"{idx}. {title}")
        print("0. Exit")

        try:
            choice = int(input("\nChoose an option: "))
        except ValueError:
            print("Invalid input, enter a number.")
            continue

        if choice == 0:
            print("Goodbye!")
            break
        elif 1 <= choice <= len(sections):
            title, fn = sections[choice-1]
            print("="*80)
            print(title)
            print("="*80)
            try:
                out = fn()
                print(out.strip())
            except Exception as e:
                print(f"[Error] {e}")
            print("\n")
        else:
            print("Invalid choice, try again.")

if __name__ == "__main__":
    main()
