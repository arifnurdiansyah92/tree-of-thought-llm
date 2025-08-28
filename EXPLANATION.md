# Understanding `challenge_solver.py`: A Simple Guide to Tree of Thought Prompting

This document explains the `challenge_solver.py` script. It's designed for prompt engineering learners at Coding BN to understand a powerful technique called **Tree of Thought (ToT)**.

## What is Tree of Thought Prompting?

Imagine you have a difficult problem. Instead of trying to find the answer in one single step, you probably think about it:
1.  You **brainstorm** a few different ways to approach the problem.
2.  You **evaluate** those approaches: "Is this a good idea? Is that one better?"
3.  You **choose** the most promising approach.
4.  You then **execute** that approach to get the final answer.

Tree of Thought (ToT) prompting makes a Large Language Model (LLM) like GPT do the same thing. Instead of asking for a direct answer, we guide the AI to:
1.  **Generate** multiple possible solutions or "thoughts" (the branches of the tree).
2.  **Evaluate** how good each of those thoughts is.
3.  **Select** the best thought(s) and discard the bad ones (pruning the tree).
4.  **Finalize** the answer based on the best thought.

This helps the AI produce much better, more reliable results for complex tasks.

## How the `challenge_solver.py` Script Works

The script implements the Tree of Thought process in four main steps, using helper functions.

### The Core Process

1.  **`generate_candidates()`**: This is the brainstorming step. It asks the LLM to generate several different plans or solutions (`GEN_SAMPLES = 4` means it asks for 4 ideas).
2.  **`evaluate_candidates()`**: This is the judging step. It asks the LLM to act like a panel of judges (`EVAL_VOTES = 3` means 3 judges) and score each candidate solution based on criteria we provide.
3.  **`select_topk()`**: This is the selection step. It takes the scores from the evaluation and picks the best-ranked solutions (`TOP_K = 2` means it keeps the top 2).
4.  **`finalize()`**: This is the final execution step. It takes the winning solution(s) and tells the LLM to use that plan to create the final, detailed answer.

### Code Breakdown

Let's look at the key functions in the script.

#### `chat(system: str, user: str, ...)`
This is the most basic helper function. It takes a `system` message (which tells the AI what its role is, e.g., "You are a marketing expert") and a `user` message (the actual prompt) and sends them to the OpenAI API to get a response.

#### `generate_candidates(system_prompt: str, gen_prompt: str, n: int)`
-   **Purpose**: To brainstorm different solutions.
-   **How it works**: It constructs a prompt telling the LLM to generate `n` distinct candidate solutions for the given task (`gen_prompt`). It specifically asks for the output to be a JSON array of strings, which is easy to work with in code.

```python
def generate_candidates(system_prompt: str, gen_prompt: str, n: int) -> list[str]:
    """Ask the model to produce N distinct candidate 'thoughts' (plans/approaches)."""
    user = f"""Generate {n} DISTINCT candidate solutions/plans. 
Return ONLY a JSON array of strings (no extra text), where each string is one candidate.
---
Task:
{gen_prompt}
"""
    txt = chat(system_prompt, user)
    # ... (code to parse the JSON response)
```

#### `evaluate_candidates(system_prompt: str, eval_prompt: str, candidates: list[str], voters: int)`
-   **Purpose**: To judge the quality of the brainstormed ideas.
-   **How it works**: It gives the LLM the list of candidates and an `eval_prompt` that contains the scoring criteria. It asks the LLM to return a numeric score (0-10) for each candidate. To make the scoring more reliable, it does this multiple times (`voters = 3`) and averages the scores.

```python
def evaluate_candidates(system_prompt: str, eval_prompt: str, candidates: list[str], voters: int) -> list[float]:
    """Get average score across multiple 'voters'. Expect JSON list of scores aligning with candidates."""
    # ...
    user = f"""Evaluate the following candidates against the criteria.
Return ONLY a JSON array with one item per candidate.
Each item should be either a number (0–10) or an object like {{'id': <index>, 'score': <number>}}.
---
Evaluation Criteria:
{eval_prompt}
---
Candidates:
{cand_block}
"""
    # ...
```

#### `select_topk(candidates: list[str], scores: list[float], k: int)`
-   **Purpose**: To choose the winning ideas.
-   **How it works**: This is a simple Python function (no AI involved). It sorts the candidates by their scores from the evaluation step and returns the top `k` candidates.

#### `finalize(system_prompt: str, final_prompt: str, selected: list[str])`
-   **Purpose**: To generate the final, complete answer.
-   **How it works**: It takes the best candidate(s) chosen by `select_topk` and gives them to the LLM. The `final_prompt` tells the LLM to use these selected plans to produce a detailed, final output.

```python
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
```

### The Example Cases (`run_*` functions)

The script includes several examples like `run_marketing_campaign`, `run_logic_puzzle`, and `run_second_largest_function`. Each of these functions shows how to apply the ToT framework to a different problem.

They all follow the same pattern:
1.  Define the `system` prompt (the AI's persona).
2.  Define the `gen_prompt` (the task for brainstorming).
3.  Define the `eval_prompt` (the criteria for judging).
4.  Define the `final_prompt` (the instructions for the final answer).
5.  Call the core functions in order: `generate_candidates`, `evaluate_candidates`, `select_topk`, and `finalize`.

This shows the power of the framework: you can solve many different kinds of problems by just changing the prompts.

## How to Add Your Own Case

You can easily add your own problem to the solver by following these steps.

### 1. Create a New Function

Add a new function to the script, for example `run_my_new_case`. You can copy an existing `run_*` function to use as a template.

```python
def run_my_new_case():
    # Your prompts will go here
    # ...

    # The ToT process stays the same
    cands = generate_candidates(system, gen_prompt, GEN_SAMPLES)
    scores = evaluate_candidates(system, eval_prompt, cands, EVAL_VOTES)
    chosen = select_topk(cands, scores, TOP_K)
    return finalize(system, final_prompt, chosen)
```

### 2. Define Your Four Prompts

Inside your new function, you need to define the four key prompts for your specific problem:

-   `system`: What is the AI's role or persona? (e.g., "You are a helpful cooking assistant.")
-   `gen_prompt`: What is the brainstorming task? Be specific about what you want the AI to generate. (e.g., "Generate 3 distinct ideas for a healthy vegetarian dinner.")
-   `eval_prompt`: What are the criteria for a good idea? This is crucial for guiding the AI. (e.g., "Score each idea on (1) taste, (2) ease of preparation, and (3) nutritional balance.")
-   `final_prompt`: What should the final, detailed answer look like? (e.g., "From the best idea, write a full recipe including ingredients and step-by-step instructions.")

### 3. Add Your Case to the Menu

Finally, find the `main()` function at the bottom of the script. Add your new function to the `sections` list so you can select it from the menu when you run the script.

```python
def main():
    sections = [
        ("1A) Strategic Planning – 3-Day Marketing Campaign", run_marketing_campaign),
        # ... (other cases)
        ("4B) Algo – Most Frequent Element", run_most_frequent_algorithm),
        ("5A) My New Case - Cooking Ideas", run_my_new_case), # <-- ADD YOUR NEW CASE HERE
    ]

    # ... (the rest of the main function)
```

## Conclusion

The Tree of Thought technique implemented in this script is a powerful way to improve the quality of AI-generated answers. By forcing the model to explore, evaluate, and select from multiple lines of reasoning, you can solve more complex problems and get more reliable, well-structured results.