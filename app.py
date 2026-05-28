# ============================================================
# CFAI Smart Study Planner
# KLH University — B.Tech CSE Project
# Subject: Computational Foundations of Artificial Intelligence
#
# Run this with: streamlit run app.py
# Install dependencies: pip install streamlit pandas matplotlib
# ============================================================

import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime, date, timedelta
from collections import deque
import heapq

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CFAI Study Planner — KLH University",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS — clean student-project look, nothing too flashy ──────────────
st.markdown("""
<style>
    /* Main container padding */
    .block-container { padding-top: 1.5rem; }

    /* Simple card boxes */
    .s-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .s-card-blue  { border-left: 4px solid #2196F3; background: #e8f4fd; }
    .s-card-green { border-left: 4px solid #4CAF50; background: #e8f5e9; }
    .s-card-orange{ border-left: 4px solid #FF9800; background: #fff3e0; }
    .s-card-red   { border-left: 4px solid #F44336; background: #ffebee; }

    /* Top banner */
    .top-banner {
        background: #1a1a2e;
        color: white;
        padding: 22px 28px;
        border-radius: 10px;
        margin-bottom: 22px;
    }
    .top-banner h1 { margin: 0; font-size: 1.9em; }
    .top-banner p  { margin: 6px 0 0 0; color: #aaa; font-size: 0.95em; }

    /* Feature card on landing page */
    .feat-card {
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 14px;
        margin: 6px 0;
        background: #fafafa;
    }
    .feat-card strong { font-size: 1em; }
    .feat-card span   { color: #555; font-size: 0.88em; }

    /* Readiness badge */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82em;
        font-weight: 600;
    }

    /* Remove Streamlit default top padding in sidebar */
    [data-testid="stSidebar"] { padding-top: 0; }

    /* Limit radio button label width */
    .stRadio label { font-size: 0.92em; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA — SYLLABUS, QUIZZES, NOTES, GRAPH
# ═══════════════════════════════════════════════════════════════════════════════

SYLLABUS = {
    "CO1": {
        "title": "Foundations of AI and Python",
        "difficulty": "Medium",
        "importance": "High",
        "topics": [
            "Agent Model and Rational Agents",
            "PEAS Framework",
            "Environment Types",
            "Problem Formulation: State, Action, Transition, Cost",
            "Knowledge Representation: Graphs and Trees",
            "Knowledge Representation: Rule Sets and Constraints",
            "Python: Functions and Recursion",
            "Python: Classes and Dataclasses for State",
            "Python: Typing Hints",
            "Data Structures: dict, set, list",
            "Data Structures: Heaps and Priority Queue",
            "Trace Logging and Step-by-Step Reasoning",
            "Testing Small Algorithm Units",
        ],
    },
    "CO2": {
        "title": "Search Algorithms",
        "difficulty": "Hard",
        "importance": "Very High",
        "topics": [
            "Breadth-First Search (BFS)",
            "Depth-First Search (DFS)",
            "Uniform Cost Search (UCS)",
            "A* Search",
            "Greedy Best-First Search",
            "Heuristic Design and Evaluation",
            "Admissibility and Consistency",
            "Closed and Open Sets",
            "Tie-Breaking Strategies",
            "Memory-Bounded Variants (Concept)",
            "IDA* (Concept Only)",
            "Empirical Profiling: Node Expansions and Runtime",
            "Search on Graphs and Puzzles",
        ],
    },
    "CO3": {
        "title": "Constraint Satisfaction Problems",
        "difficulty": "Hard",
        "importance": "High",
        "topics": [
            "CSP Modeling",
            "Backtracking Search",
            "Constraint Propagation",
            "Forward Checking",
            "Arc Consistency (Intuition)",
            "MRV Heuristic",
            "Degree Heuristic",
            "LCV Heuristic",
            "Local Search for CSP: Min-Conflicts",
            "Scheduling and Timetabling",
            "SAT as Modeling Tool (Intuition)",
            "Explainability for Constraint Failures",
        ],
    },
    "CO4": {
        "title": "Adversarial Search and Decisions",
        "difficulty": "Medium",
        "importance": "High",
        "topics": [
            "Utility Functions",
            "Minimax Algorithm",
            "Alpha-Beta Pruning",
            "Evaluation Functions",
            "Depth Limits in Search",
            "Iterative Deepening (Concept)",
            "Stochastic Decisions Overview",
            "Bounded Rationality",
            "Policy Selection",
            "Multi-Agent Reasoning Basics",
        ],
    },
    "CO5": {
        "title": "Probabilistic Reasoning",
        "difficulty": "Very Hard",
        "importance": "High",
        "topics": [
            "Probability Review",
            "Bayes Rule",
            "Bayesian Networks: Structure",
            "Bayesian Networks: CPT",
            "Variable Elimination",
            "Belief Propagation (Intuition)",
            "Rejection Sampling (Concept)",
            "Likelihood Weighting (Concept)",
            "Markov Chains and HMM (Intuition)",
            "Sensor Fusion Reasoning",
            "Uncertainty-Aware Decisions",
        ],
    },
    "CO6": {
        "title": "Hybrid AI and Exam Readiness",
        "difficulty": "Hard",
        "importance": "Very High",
        "topics": [
            "Combining Search, CSP, and Probabilistic Inference",
            "Hybrid Architecture: Rule + Search + Probabilistic",
            "Explainable Reasoning Traces",
            "Performance Engineering and Failure Analysis",
            "Ethics: Bias in Heuristics",
            "Uncertainty Miscalibration",
            "Preparation for ML and DL",
            "Preparation for NLP and GenAI",
        ],
    },
}

# ─── Quiz Questions ───────────────────────────────────────────────────────────
# At least 5-6 questions per CO, based on the syllabus content
QUIZ_QUESTIONS = {
    "CO1": [
        {
            "q": "What does PEAS stand for in AI agent design?",
            "options": [
                "Performance, Environment, Actuators, Sensors",
                "Program, Execution, Action, State",
                "Problem, Evaluation, Agent, Solution",
                "Process, Environment, Algorithm, Search",
            ],
            "answer": 0,
            "topic": "PEAS Framework",
        },
        {
            "q": "Which of the following is a fully observable environment?",
            "options": ["Poker game", "Chess game", "Partially lit room", "Weather forecasting"],
            "answer": 1,
            "topic": "Environment Types",
        },
        {
            "q": "In problem formulation, the transition model defines:",
            "options": [
                "The start state",
                "The goal state",
                "How actions change states",
                "The cost of each action",
            ],
            "answer": 2,
            "topic": "Problem Formulation: State, Action, Transition, Cost",
        },
        {
            "q": "Which Python data structure gives O(1) average-time lookup by key?",
            "options": ["List", "Dictionary", "Tuple", "Stack"],
            "answer": 1,
            "topic": "Data Structures: dict, set, list",
        },
        {
            "q": "A rational agent acts to:",
            "options": [
                "Always find the globally optimal solution",
                "Maximize its expected performance measure",
                "Never make mistakes",
                "Use machine learning only",
            ],
            "answer": 1,
            "topic": "Agent Model and Rational Agents",
        },
        {
            "q": "Which Python module provides a heap-based priority queue?",
            "options": ["queue", "heapq", "collections", "bisect"],
            "answer": 1,
            "topic": "Data Structures: Heaps and Priority Queue",
        },
    ],
    "CO2": [
        {
            "q": "BFS guarantees the shortest path when:",
            "options": [
                "All edges have equal cost",
                "The graph has no cycles",
                "The heuristic is admissible",
                "The graph is weighted",
            ],
            "answer": 0,
            "topic": "Breadth-First Search (BFS)",
        },
        {
            "q": "DFS uses which data structure internally?",
            "options": ["Queue (FIFO)", "Heap", "Stack (LIFO)", "Deque"],
            "answer": 2,
            "topic": "Depth-First Search (DFS)",
        },
        {
            "q": "A heuristic is admissible if it:",
            "options": [
                "Always overestimates the cost to the goal",
                "Always underestimates (or equals) the real cost",
                "Equals the actual cost exactly",
                "Is always zero",
            ],
            "answer": 1,
            "topic": "Admissibility and Consistency",
        },
        {
            "q": "In A* search, f(n) equals:",
            "options": ["g(n) + h(n)", "h(n) - g(n)", "g(n) × h(n)", "h(n) only"],
            "answer": 0,
            "topic": "A* Search",
        },
        {
            "q": "Greedy Best-First Search selects the next node based on:",
            "options": [
                "g(n) — cumulative path cost",
                "h(n) — estimated cost to goal",
                "f(n) = g(n) + h(n)",
                "Depth of the node",
            ],
            "answer": 1,
            "topic": "Greedy Best-First Search",
        },
        {
            "q": "Which algorithm always expands the node with the lowest cumulative path cost?",
            "options": ["BFS", "DFS", "UCS", "Greedy Search"],
            "answer": 2,
            "topic": "Uniform Cost Search (UCS)",
        },
    ],
    "CO3": [
        {
            "q": "In a CSP, a constraint is:",
            "options": [
                "A time limit on computation",
                "A restriction on which value combinations are valid",
                "A type of search algorithm",
                "A heuristic function",
            ],
            "answer": 1,
            "topic": "CSP Modeling",
        },
        {
            "q": "The MRV heuristic selects the variable with:",
            "options": [
                "The most remaining legal values",
                "The fewest remaining legal values",
                "The highest degree",
                "The largest domain",
            ],
            "answer": 1,
            "topic": "MRV Heuristic",
        },
        {
            "q": "Forward checking removes values that:",
            "options": [
                "Are too large for the variable",
                "Conflict with the current partial assignment for future variables",
                "Are not prime numbers",
                "Violate arc consistency in past variables",
            ],
            "answer": 1,
            "topic": "Forward Checking",
        },
        {
            "q": "Min-Conflicts is classified as:",
            "options": [
                "A complete backtracking search",
                "A local search method for CSP",
                "An uninformed search",
                "An adversarial search",
            ],
            "answer": 1,
            "topic": "Local Search for CSP: Min-Conflicts",
        },
        {
            "q": "Arc consistency (AC-3) ensures that:",
            "options": [
                "All arcs have equal weight",
                "For every value of X, there is a consistent value for Y",
                "No backtracking is ever needed",
                "The CSP has a unique solution",
            ],
            "answer": 1,
            "topic": "Arc Consistency (Intuition)",
        },
        {
            "q": "LCV (Least Constraining Value) prefers the value that:",
            "options": [
                "Rules out the most values in neighboring variables",
                "Rules out the fewest values in neighboring variables",
                "Is the smallest number in the domain",
                "Was assigned first in the domain list",
            ],
            "answer": 1,
            "topic": "LCV Heuristic",
        },
    ],
    "CO4": [
        {
            "q": "In the Minimax algorithm, the MAX player always chooses the move with:",
            "options": [
                "The minimum score",
                "The maximum score",
                "A random score",
                "The average score",
            ],
            "answer": 1,
            "topic": "Minimax Algorithm",
        },
        {
            "q": "Alpha-Beta pruning is designed to:",
            "options": [
                "Speed up Minimax by skipping irrelevant branches",
                "Find the optimal CSP solution",
                "Make BFS use less memory",
                "Train a machine learning model",
            ],
            "answer": 0,
            "topic": "Alpha-Beta Pruning",
        },
        {
            "q": "A utility function in AI represents:",
            "options": [
                "How useful a Python library is",
                "The desirability of a state to an agent",
                "The memory consumed by an algorithm",
                "The processing speed of the CPU",
            ],
            "answer": 1,
            "topic": "Utility Functions",
        },
        {
            "q": "Bounded rationality describes an agent that:",
            "options": [
                "Is always perfectly rational",
                "Makes reasonable decisions given limited time and resources",
                "Has no goals at all",
                "Uses only exact computation",
            ],
            "answer": 1,
            "topic": "Bounded Rationality",
        },
        {
            "q": "An evaluation function in game trees is needed when:",
            "options": [
                "The game tree is fully explored to terminal states",
                "Search is cut off before reaching terminal states",
                "Alpha-Beta pruning is not applied",
                "The game has only one player",
            ],
            "answer": 1,
            "topic": "Evaluation Functions",
        },
        {
            "q": "In a zero-sum two-player game, if one player wins by +5, the other gets:",
            "options": ["+5", "0", "-5", "Unpredictable"],
            "answer": 2,
            "topic": "Minimax Algorithm",
        },
    ],
    "CO5": [
        {
            "q": "Bayes' Rule is primarily used to:",
            "options": [
                "Find the shortest path in a graph",
                "Update the probability of a hypothesis given new evidence",
                "Solve constraint satisfaction problems",
                "Search game trees",
            ],
            "answer": 1,
            "topic": "Bayes Rule",
        },
        {
            "q": "In a Bayesian Network, CPT stands for:",
            "options": [
                "Conditional Probability Table",
                "Complete Path Table",
                "Constraint Propagation Tree",
                "Cost Per Topic",
            ],
            "answer": 0,
            "topic": "Bayesian Networks: CPT",
        },
        {
            "q": "A Hidden Markov Model is best described as:",
            "options": [
                "A graph with weighted edges for shortest paths",
                "A model where true states are hidden and only observations are visible",
                "A technique for solving timetabling CSPs",
                "A game-playing algorithm",
            ],
            "answer": 1,
            "topic": "Markov Chains and HMM (Intuition)",
        },
        {
            "q": "Variable Elimination is a technique for:",
            "options": [
                "Removing columns from a dataset",
                "Exact probabilistic inference in Bayesian Networks",
                "Constraint propagation in CSPs",
                "Reducing the branching factor in BFS",
            ],
            "answer": 1,
            "topic": "Variable Elimination",
        },
        {
            "q": "Rejection Sampling works by:",
            "options": [
                "Removing variables that violate constraints",
                "Generating samples and discarding those inconsistent with evidence",
                "Eliminating variables one by one from a joint distribution",
                "Using backtracking to find consistent assignments",
            ],
            "answer": 1,
            "topic": "Rejection Sampling (Concept)",
        },
        {
            "q": "The notation P(A|B) means:",
            "options": [
                "Probability of A and B both occurring",
                "Probability of A given that B has occurred",
                "Probability of B given that A has occurred",
                "Probability of A or B occurring",
            ],
            "answer": 1,
            "topic": "Bayes Rule",
        },
    ],
    "CO6": [
        {
            "q": "Explainable AI (XAI) matters primarily because:",
            "options": [
                "It makes AI systems run faster",
                "It helps users understand and trust AI decisions",
                "It reduces the memory needed by AI",
                "It removes the need for training data",
            ],
            "answer": 1,
            "topic": "Explainable Reasoning Traces",
        },
        {
            "q": "A hybrid AI system combines:",
            "options": [
                "Only search algorithms",
                "Only probabilistic methods",
                "Multiple techniques like search, CSP, and probabilistic reasoning",
                "Only rule-based expert systems",
            ],
            "answer": 2,
            "topic": "Hybrid Architecture: Rule + Search + Probabilistic",
        },
        {
            "q": "Bias in heuristics can cause:",
            "options": [
                "Faster search times always",
                "Unfair or systematically wrong decisions in AI systems",
                "Always better performance",
                "Simpler, shorter code",
            ],
            "answer": 1,
            "topic": "Ethics: Bias in Heuristics",
        },
        {
            "q": "Uncertainty miscalibration means the AI's:",
            "options": [
                "Code has syntax errors",
                "Confidence values do not match actual probabilities",
                "Model has too many parameters",
                "Search heuristic is inconsistent",
            ],
            "answer": 1,
            "topic": "Uncertainty Miscalibration",
        },
        {
            "q": "CO6's main focus is:",
            "options": [
                "Studying one algorithm deeply",
                "Integrating all CFAI concepts into complete AI systems",
                "Only probabilistic reasoning",
                "Only search algorithms",
            ],
            "answer": 1,
            "topic": "Combining Search, CSP, and Probabilistic Inference",
        },
        {
            "q": "Performance engineering in AI involves:",
            "options": [
                "Only writing faster Python code",
                "Analyzing, measuring, and improving AI systems while identifying failure modes",
                "Using only built-in Python functions",
                "Avoiding recursion in all algorithms",
            ],
            "answer": 1,
            "topic": "Performance Engineering and Failure Analysis",
        },
    ],
}

# ─── Study Notes ─────────────────────────────────────────────────────────────
NOTES = {
    "PEAS": {
        "co": "CO1",
        "definition": "PEAS stands for Performance measure, Environment, Actuators, and Sensors. It is a standard framework for describing what an AI agent is and what it needs to do.",
        "key_points": [
            "Performance measure: How we judge whether the agent is doing well.",
            "Environment: The world the agent operates in (room, road, game board, etc.).",
            "Actuators: The actions the agent can perform (wheels, screen output, etc.).",
            "Sensors: How the agent perceives the world (cameras, keyboards, etc.).",
        ],
        "example": "Self-driving car — Performance: safe driving, obeying laws. Environment: roads, traffic. Actuators: steering, brakes, accelerator. Sensors: cameras, GPS, radar.",
        "exam_hint": "Always write all four components and give a concrete example. Questions may ask you to describe PEAS for a robot, game agent, or medical system.",
    },
    "Problem Formulation": {
        "co": "CO1",
        "definition": "Problem formulation is the process of defining a search problem precisely so an algorithm can solve it. It has five components: initial state, actions, transition model, goal test, and path cost.",
        "key_points": [
            "Initial State: Where the agent starts.",
            "Actions: All possible moves from any state.",
            "Transition Model: What state results from an action in a given state.",
            "Goal Test: A function that checks whether the current state is the goal.",
            "Path Cost: The total cost of the sequence of actions taken.",
        ],
        "example": "8-puzzle: States are board configurations. Actions are tile slides. Goal is the sorted configuration. Cost is the number of moves.",
        "exam_hint": "Be ready to write formal problem formulation for 8-puzzle, route-finding, N-queens, or water-jug problems.",
    },
    "BFS": {
        "co": "CO2",
        "definition": "Breadth-First Search explores nodes level by level, using a queue. It visits all nodes at depth d before visiting any node at depth d+1.",
        "key_points": [
            "Data structure: Queue (FIFO).",
            "Complete: Yes — always finds a solution if one exists in finite graphs.",
            "Optimal: Yes — when all step costs are equal.",
            "Time and space complexity: O(b^d) where b is branching factor, d is depth.",
        ],
        "example": "Finding the shortest number of moves in a maze by exploring all cells at distance 1, then distance 2, and so on.",
        "exam_hint": "BFS is optimal only for unweighted graphs. For weighted graphs, use UCS or A*. BFS uses a lot of memory.",
    },
    "DFS": {
        "co": "CO2",
        "definition": "Depth-First Search explores as far as possible along one path before backtracking. It uses a stack.",
        "key_points": [
            "Data structure: Stack (LIFO).",
            "Complete: No — can get stuck in infinite loops without cycle detection.",
            "Optimal: No — does not guarantee shortest path.",
            "Space complexity: O(bm) — much more memory-efficient than BFS.",
        ],
        "example": "Going down one path of a maze until a dead end, then backtracking to try a different branch.",
        "exam_hint": "DFS uses less memory than BFS but is not guaranteed to find the optimal or even any solution in infinite graphs without visited tracking.",
    },
    "UCS": {
        "co": "CO2",
        "definition": "Uniform Cost Search expands the node with the lowest cumulative path cost. It is essentially Dijkstra's algorithm adapted for AI search.",
        "key_points": [
            "Data structure: Priority queue ordered by path cost g(n).",
            "Complete: Yes.",
            "Optimal: Yes — always finds the least-cost path.",
            "When all costs are equal, UCS behaves like BFS.",
        ],
        "example": "Finding the cheapest bus route between two cities when roads have different ticket prices.",
        "exam_hint": "UCS is optimal because it always expands the cheapest path first. It does not use a heuristic.",
    },
    "A*": {
        "co": "CO2",
        "definition": "A* Search combines the actual path cost g(n) with an estimated cost to the goal h(n). It selects nodes based on f(n) = g(n) + h(n).",
        "key_points": [
            "f(n) = g(n) + h(n).",
            "Optimal and complete if the heuristic is admissible.",
            "Admissible means h(n) never overestimates the real remaining cost.",
            "Consistent (monotone): h(n) ≤ cost(n, a, n') + h(n') for each step.",
        ],
        "example": "GPS navigation: g(n) is the road distance driven so far, h(n) is the straight-line distance to the destination.",
        "exam_hint": "A* is the most important algorithm in CO2. Know f(n) = g(n) + h(n) and what admissibility means. Practice tracing A* on small graphs.",
    },
    "Greedy Search": {
        "co": "CO2",
        "definition": "Greedy Best-First Search selects the node that appears closest to the goal, using only the heuristic h(n). It ignores the path cost so far.",
        "key_points": [
            "Uses only h(n) — no g(n) component.",
            "Not optimal — can find non-shortest paths.",
            "Usually faster than A* but less reliable.",
            "Complete in finite spaces with repeated-state checking.",
        ],
        "example": "Choosing the road that points most directly toward your destination, ignoring road quality or traffic.",
        "exam_hint": "The key exam distinction: Greedy uses h(n) only; A* uses f(n) = g(n) + h(n). Greedy is faster but not optimal.",
    },
    "CSP": {
        "co": "CO3",
        "definition": "A Constraint Satisfaction Problem has three components: variables, domains (possible values), and constraints (rules on valid value combinations).",
        "key_points": [
            "Variables: What needs to be decided/assigned.",
            "Domains: The set of values each variable can take.",
            "Constraints: Rules that must be satisfied by the assignment.",
            "Solution: A complete assignment that satisfies all constraints.",
        ],
        "example": "Map coloring — Variables are regions, domain is {Red, Green, Blue}, constraint is no two adjacent regions can have the same color.",
        "exam_hint": "Know how to model common problems as CSPs: map coloring, N-queens, Sudoku, timetabling. Know the terms variables, domains, and constraints.",
    },
    "MRV": {
        "co": "CO3",
        "definition": "Minimum Remaining Values heuristic selects the variable with the fewest legal values left in its domain for assignment next.",
        "key_points": [
            "Also called the 'fail-first' heuristic.",
            "Helps detect failures early and prune the search space.",
            "It is a variable ordering heuristic (not a value ordering heuristic).",
            "Used inside backtracking search for CSPs.",
        ],
        "example": "In Sudoku, fill the cell that has the fewest possible numbers remaining.",
        "exam_hint": "MRV = fewest remaining values = fail-first. Compare with LCV which is about value ordering.",
    },
    "LCV": {
        "co": "CO3",
        "definition": "Least Constraining Value heuristic selects the value that rules out the fewest choices for neighboring unassigned variables.",
        "key_points": [
            "Value ordering heuristic (contrast: MRV is variable ordering).",
            "Prefers the value that keeps the most options open.",
            "Reduces backtracking by avoiding early domain wipeouts.",
        ],
        "example": "In map coloring, choose the color that does not conflict with the most of the neighbor's remaining values.",
        "exam_hint": "MRV picks which variable to assign next. LCV picks which value to try first. Both are used together in efficient CSP solvers.",
    },
    "Minimax": {
        "co": "CO4",
        "definition": "Minimax is an algorithm for two-player zero-sum games. The MAX player tries to maximize the score; the MIN player tries to minimize it. They alternate turns.",
        "key_points": [
            "MAX player: picks move with the highest value.",
            "MIN player: picks move with the lowest value.",
            "Recursively evaluates the entire game tree.",
            "Terminal states have utility values (e.g., +1, -1, 0).",
        ],
        "example": "Tic-Tac-Toe: X (MAX) wants to maximize utility. O (MIN) wants to minimize it. Minimax finds the best strategy for both.",
        "exam_hint": "Draw and trace a small game tree. Know that MAX and MIN players alternate, and terminal nodes have utilities.",
    },
    "Alpha-Beta Pruning": {
        "co": "CO4",
        "definition": "Alpha-Beta Pruning is an optimization of Minimax that skips (prunes) branches that cannot influence the final decision, without changing the result.",
        "key_points": [
            "Alpha (α): best value MAX can guarantee so far.",
            "Beta (β): best value MIN can guarantee so far.",
            "Prune a branch when α ≥ β.",
            "Gives the same result as Minimax, just faster.",
        ],
        "example": "If MAX already found a guaranteed value of 5, any MIN node that goes below 5 can be ignored — MAX would never choose it.",
        "exam_hint": "Alpha-beta produces identical results to Minimax. It just avoids evaluating branches that cannot change the outcome. Know α and β update rules.",
    },
    "Bayes Rule": {
        "co": "CO5",
        "definition": "Bayes' Rule is a formula to update the probability of a hypothesis H given new evidence E: P(H|E) = P(E|H) × P(H) / P(E).",
        "key_points": [
            "P(H|E): posterior — what we want to know.",
            "P(E|H): likelihood — how probable is the evidence if H is true.",
            "P(H): prior — our belief before seeing evidence.",
            "P(E): marginal — total probability of seeing the evidence.",
        ],
        "example": "Medical diagnosis: P(Disease | Positive Test) = P(Positive Test | Disease) × P(Disease) / P(Positive Test).",
        "exam_hint": "Write the formula and identify all four terms. Practice computing with numbers. This is heavily tested in CO5.",
    },
    "Bayesian Networks": {
        "co": "CO5",
        "definition": "A Bayesian Network is a Directed Acyclic Graph (DAG) where nodes are random variables and edges show conditional dependencies. Each node has a CPT.",
        "key_points": [
            "Nodes represent random variables.",
            "Directed edges show causal or conditional dependence.",
            "CPT (Conditional Probability Table) stores P(node | parents).",
            "Allows compact representation of a large joint distribution.",
        ],
        "example": "Rain → Sprinkler → Wet Grass. Knowing it rains affects whether the sprinkler is on, which affects whether the grass is wet.",
        "exam_hint": "Know how to read a CPT and compute probabilities from a small Bayesian Network. Variable elimination is the main inference method.",
    },
    "HMM": {
        "co": "CO5",
        "definition": "A Hidden Markov Model has hidden states (which we cannot observe directly) and observable outputs. We use observations to infer the hidden states.",
        "key_points": [
            "Hidden states: the true underlying state we want to know.",
            "Observations: what we can actually measure.",
            "Transition probabilities: how states change over time.",
            "Emission probabilities: probability of an observation given a state.",
        ],
        "example": "Weather (hidden: Sunny/Rainy) affects umbrella usage (observable). We see umbrellas and try to infer the weather.",
        "exam_hint": "Key distinction: states are hidden, observations are visible. HMM is used for speech recognition, tracking, and part-of-speech tagging.",
    },
    "Explainable AI": {
        "co": "CO6",
        "definition": "Explainable AI (XAI) refers to AI systems that can clearly explain their reasoning and decisions in terms humans can understand.",
        "key_points": [
            "Transparency: the system shows how a decision was reached.",
            "Trust: users trust systems they understand.",
            "Accountability: critical in medical, legal, and financial domains.",
            "Contrasts with black-box models that give outputs without explanations.",
        ],
        "example": "Loan rejection system that says 'Rejected: income below threshold AND credit score below 650' — this is explainable.",
        "exam_hint": "XAI is both a technical goal and an ethical requirement. Know why it matters and give an example of an explainable decision trace.",
    },
    "Hybrid AI": {
        "co": "CO6",
        "definition": "A Hybrid AI system combines multiple AI paradigms — such as rule-based reasoning, search algorithms, and probabilistic methods — to handle complex real-world problems.",
        "key_points": [
            "Uses the strengths of each AI method together.",
            "Example: rules for obvious cases + Bayesian network for uncertainty + search for planning.",
            "More robust and explainable than single-method systems.",
            "CO6 is about designing and understanding such combined systems.",
        ],
        "example": "A medical diagnosis system: rules for obvious symptoms, Bayesian networks for uncertain evidence, A* search for treatment planning.",
        "exam_hint": "CO6 is about integration. Be ready to sketch a simple hybrid AI architecture combining at least two CFAI techniques with justification.",
    },
}

# ─── Graph for Algorithm Visualizer ──────────────────────────────────────────
# Small, fixed weighted graph so results are easy to verify by hand
GRAPH = {
    "A": {"B": 1, "C": 4},
    "B": {"A": 1, "D": 2, "E": 5},
    "C": {"A": 4, "F": 3},
    "D": {"B": 2, "G": 3},
    "E": {"B": 5, "G": 1},
    "F": {"C": 3, "G": 2},
    "G": {"D": 3, "E": 1, "F": 2},
}
# Straight-line distance heuristic to node G
HEURISTICS = {"A": 6, "B": 4, "C": 5, "D": 2, "E": 1, "F": 3, "G": 0}
GRAPH_NODES = list(GRAPH.keys())

# Fixed node positions for graph drawing
NODE_POS = {
    "A": (0.0, 2.0),
    "B": (1.2, 3.2),
    "C": (1.2, 0.8),
    "D": (2.5, 3.8),
    "E": (2.5, 2.6),
    "F": (2.5, 0.4),
    "G": (3.8, 2.0),
}


# ═══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def init_session():
    """Set up session_state defaults on first run."""
    defaults = {
        "logged_in": False,
        "is_admin": False,
        "current_user": None,
        "page": "landing",
        "quiz_active": False,
        "quiz_co": None,
        "quiz_submitted": False,
        "users": {
            # Demo student account so you can test without signing up
            "student@klh.edu": {
                "name": "Demo Student",
                "roll": "21BCE1234",
                "email": "student@klh.edu",
                "password": "student123",
                "semester": "6",
                "exam_date": str(date.today() + timedelta(days=30)),
                "daily_hours": 3,
                "level": "Average",
                "completed_topics": {},
                "quiz_scores": {},
                "study_plan": [],
            }
        },
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_user():
    """Return the current student's data dict, or None."""
    if st.session_state.current_user:
        return st.session_state.users.get(st.session_state.current_user)
    return None


def save_user(data):
    """Write updated data back into session_state."""
    if st.session_state.current_user:
        st.session_state.users[st.session_state.current_user] = data


def go(page):
    """Navigate to a page and rerun."""
    st.session_state.page = page
    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
#  SEARCH ALGORITHMS
# ═══════════════════════════════════════════════════════════════════════════════

def bfs(graph, start, goal):
    queue = deque([[start]])
    visited, seen = [], set()
    while queue:
        path = queue.popleft()
        node = path[-1]
        if node in seen:
            continue
        visited.append(node)
        seen.add(node)
        if node == goal:
            cost = sum(graph[path[i]][path[i + 1]] for i in range(len(path) - 1))
            return visited, path, cost
        for nb in graph.get(node, {}):
            if nb not in seen:
                queue.append(path + [nb])
    return visited, [], float("inf")


def dfs(graph, start, goal):
    stack = [[start]]
    visited, seen = [], set()
    while stack:
        path = stack.pop()
        node = path[-1]
        if node in seen:
            continue
        visited.append(node)
        seen.add(node)
        if node == goal:
            cost = sum(graph[path[i]][path[i + 1]] for i in range(len(path) - 1))
            return visited, path, cost
        for nb in reversed(list(graph.get(node, {}).keys())):
            if nb not in seen:
                stack.append(path + [nb])
    return visited, [], float("inf")


def ucs(graph, start, goal):
    pq = [(0, [start])]
    visited, seen = [], set()
    while pq:
        cost, path = heapq.heappop(pq)
        node = path[-1]
        if node in seen:
            continue
        visited.append(node)
        seen.add(node)
        if node == goal:
            return visited, path, cost
        for nb, w in graph.get(node, {}).items():
            if nb not in seen:
                heapq.heappush(pq, (cost + w, path + [nb]))
    return visited, [], float("inf")


def greedy(graph, start, goal, h):
    pq = [(h.get(start, 0), [start])]
    visited, seen = [], set()
    while pq:
        _, path = heapq.heappop(pq)
        node = path[-1]
        if node in seen:
            continue
        visited.append(node)
        seen.add(node)
        if node == goal:
            cost = sum(graph[path[i]][path[i + 1]] for i in range(len(path) - 1))
            return visited, path, cost
        for nb in graph.get(node, {}):
            if nb not in seen:
                heapq.heappush(pq, (h.get(nb, 0), path + [nb]))
    return visited, [], float("inf")


def astar(graph, start, goal, h):
    pq = [(h.get(start, 0), 0, [start])]
    visited, seen = [], set()
    while pq:
        f, g, path = heapq.heappop(pq)
        node = path[-1]
        if node in seen:
            continue
        visited.append(node)
        seen.add(node)
        if node == goal:
            return visited, path, g
        for nb, w in graph.get(node, {}).items():
            if nb not in seen:
                ng = g + w
                heapq.heappush(pq, (ng + h.get(nb, 0), ng, path + [nb]))
    return visited, [], float("inf")


# ═══════════════════════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS (used across pages)
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_readiness(user):
    """
    Exam readiness estimate:
      40% from syllabus completion
      40% from quiz average
      20% from time remaining
    """
    completed = user.get("completed_topics", {})
    quiz_scores = user.get("quiz_scores", {})

    total = sum(len(SYLLABUS[co]["topics"]) for co in SYLLABUS)
    done = sum(len(completed.get(co, [])) for co in SYLLABUS)
    comp_pct = (done / total * 100) if total else 0

    quiz_avg = sum(quiz_scores.values()) / len(quiz_scores) if quiz_scores else 0

    try:
        exam_dt = datetime.strptime(user["exam_date"], "%Y-%m-%d").date()
    except Exception:
        exam_dt = date.today() + timedelta(days=30)

    days_left = max(0, (exam_dt - date.today()).days)

    if days_left > 20:
        time_score = 100
    elif days_left > 10:
        time_score = 70
    elif days_left > 5:
        time_score = 40
    else:
        time_score = 10

    readiness = comp_pct * 0.4 + quiz_avg * 0.4 + time_score * 0.2

    return {
        "readiness": round(readiness, 1),
        "comp_pct": round(comp_pct, 1),
        "quiz_avg": round(quiz_avg, 1),
        "time_score": time_score,
        "days_left": days_left,
        "done": done,
        "total": total,
    }


def generate_study_plan(user):
    """
    Simple greedy study plan generator.
    Priority Score = difficulty + importance + weakness_penalty
    Topics are assigned to days respecting the daily hour limit.
    """
    completed = user.get("completed_topics", {})
    quiz_scores = user.get("quiz_scores", {})
    daily_hours = user.get("daily_hours", 3)

    try:
        exam_dt = datetime.strptime(user["exam_date"], "%Y-%m-%d").date()
    except Exception:
        exam_dt = date.today() + timedelta(days=30)

    today = date.today()
    if exam_dt <= today:
        return []

    # Build pending topic list with priority scores
    tasks = []
    for co, info in SYLLABUS.items():
        comp = completed.get(co, [])
        qs = quiz_scores.get(co, 50)
        weakness = max(0, (100 - qs) / 100)

        diff_val = {"Medium": 2, "Hard": 3, "Very Hard": 4}.get(info["difficulty"], 2)
        imp_val = {"High": 3, "Very High": 4}.get(info["importance"], 3)

        for topic in info["topics"]:
            if topic not in comp:
                score = diff_val + imp_val + weakness * 3
                tasks.append(
                    {
                        "CO": co,
                        "Topic": topic,
                        "Priority Score": round(score, 1),
                        "Est. Time (hrs)": round(diff_val * 0.5, 1),
                        "Difficulty": info["difficulty"],
                    }
                )

    tasks.sort(key=lambda x: -x["Priority Score"])

    plan = []
    cur_date = today
    hours_used = 0.0

    for task in tasks:
        if cur_date >= exam_dt - timedelta(days=3):
            break
        if hours_used + task["Est. Time (hrs)"] > daily_hours:
            cur_date += timedelta(days=1)
            hours_used = 0.0
            if cur_date >= exam_dt - timedelta(days=3):
                break
        plan.append(
            {
                "Date": cur_date.strftime("%d %b %Y"),
                "CO": task["CO"],
                "Topic": task["Topic"],
                "Est. Time (hrs)": task["Est. Time (hrs)"],
                "Priority Score": task["Priority Score"],
                "Difficulty": task["Difficulty"],
                "Status": "Pending",
            }
        )
        hours_used += task["Est. Time (hrs)"]

    # Add a short revision block in the last 3 days
    rev_topics = [
        "A* Search",
        "CSP Modeling",
        "Bayes Rule",
        "Minimax Algorithm",
        "PEAS Framework",
        "Hybrid Architecture: Rule + Search + Probabilistic",
    ]
    rev_start = exam_dt - timedelta(days=3)
    for i, rt in enumerate(rev_topics):
        rd = rev_start + timedelta(days=i // 2)
        if rd < exam_dt:
            plan.append(
                {
                    "Date": rd.strftime("%d %b %Y"),
                    "CO": "All",
                    "Topic": f"[REVISION] {rt}",
                    "Est. Time (hrs)": 1.0,
                    "Priority Score": 10.0,
                    "Difficulty": "Review",
                    "Status": "Pending",
                }
            )

    return plan


# ═══════════════════════════════════════════════════════════════════════════════
#  GRAPH DRAWING HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def draw_graph(visited_nodes, final_path, start, goal):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("#f8f9fa")

    drawn = set()
    for node, neighbors in GRAPH.items():
        for nb, w in neighbors.items():
            edge = tuple(sorted([node, nb]))
            if edge in drawn:
                continue
            drawn.add(edge)
            x1, y1 = NODE_POS[node]
            x2, y2 = NODE_POS[nb]
            ax.plot([x1, x2], [y1, y2], color="#bbb", linewidth=1.8, zorder=1)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(
                mx, my, str(w), fontsize=8, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"),
                zorder=2,
            )

    # Highlight path edges
    if final_path:
        for i in range(len(final_path) - 1):
            x1, y1 = NODE_POS[final_path[i]]
            x2, y2 = NODE_POS[final_path[i + 1]]
            ax.plot([x1, x2], [y1, y2], color="#E53935", linewidth=3, zorder=3)

    # Draw nodes
    for node, (x, y) in NODE_POS.items():
        if node == start:
            color, ec = "#4CAF50", "#2E7D32"
        elif node == goal:
            color, ec = "#F44336", "#B71C1C"
        elif node in final_path:
            color, ec = "#FF9800", "#E65100"
        elif node in visited_nodes:
            color, ec = "#90CAF9", "#1565C0"
        else:
            color, ec = "#E0E0E0", "#757575"

        circle = plt.Circle((x, y), 0.28, color=color, ec=ec, linewidth=1.5, zorder=4)
        ax.add_patch(circle)
        ax.text(x, y, node, ha="center", va="center", fontsize=12,
                fontweight="bold", color="white" if color != "#E0E0E0" else "#333", zorder=5)

    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-0.3, 4.5)
    ax.axis("off")

    legend_patches = [
        mpatches.Patch(color="#4CAF50", label="Start"),
        mpatches.Patch(color="#F44336", label="Goal"),
        mpatches.Patch(color="#FF9800", label="Final Path"),
        mpatches.Patch(color="#90CAF9", label="Visited"),
        mpatches.Patch(color="#E0E0E0", label="Not Visited"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8, framealpha=0.9)

    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

# ── 1. Landing Page ───────────────────────────────────────────────────────────
def page_landing():
    st.markdown("""
    <div class="top-banner">
        <div style="font-size:0.9em;color:#aaa;margin-bottom:6px;">KLH University — Department of Computer Science and Engineering</div>
        <h1>CFAI Smart Study Planner</h1>
        <p>A Python-based study assistant for CO1 to CO6 preparation &nbsp;|&nbsp; B.Tech CSE</p>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "This is a college project built for students preparing the CFAI (Computational Foundations of "
        "Artificial Intelligence) course. It helps you plan your study sessions, track your syllabus "
        "progress, take quizzes, visualize search algorithms, and estimate your exam readiness."
    )

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        if st.button("Login", use_container_width=True, type="primary"):
            go("login")
    with col2:
        if st.button("Sign Up", use_container_width=True):
            go("signup")
    with col3:
        if st.button("Quick Demo (skip login)", use_container_width=True):
            st.session_state.logged_in = True
            st.session_state.is_admin = False
            st.session_state.current_user = "student@klh.edu"
            go("dashboard")

    st.markdown("---")
    st.subheader("What's inside")

    features = [
        ("Study Planner", "Generates a day-wise schedule based on your exam date, daily hours, and topic difficulty."),
        ("Syllabus Tracker", "Track your CO1–CO6 progress topic by topic and mark completed ones."),
        ("Quiz System", "MCQ quiz for each CO. See your score, correct answers, and what to revise."),
        ("Recommendations", "Suggests the next topic to study using a simple priority formula."),
        ("Exam Readiness", "Estimates how prepared you are based on completion, quiz scores, and time left."),
        ("Algorithm Visualizer", "Step-by-step BFS, DFS, UCS, Greedy, and A* on a sample graph."),
        ("CSP Timetable", "Generates a timetable using constraint satisfaction logic (CO3 demo)."),
        ("Notes", "Quick-reference notes for every important CFAI topic."),
    ]

    cols = st.columns(2)
    for i, (title, desc) in enumerate(features):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="feat-card">
                <strong>{title}</strong><br>
                <span>{desc}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<p style='color:#888;font-size:0.82em;text-align:center;'>"
        "KLH University &nbsp;|&nbsp; CFAI Project &nbsp;|&nbsp; Built with Python and Streamlit"
        "</p>",
        unsafe_allow_html=True,
    )


# ── 2. Sign Up Page ───────────────────────────────────────────────────────────
def page_signup():
    st.title("Create Account")
    st.write("Fill in your details below.")

    with st.form("signup_form"):
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Full Name")
            roll = st.text_input("Roll Number")
            email = st.text_input("Email")
        with c2:
            password = st.text_input("Password", type="password")
            confirm = st.text_input("Confirm Password", type="password")
            semester = st.selectbox("Semester", [str(i) for i in range(1, 9)])

        c3, c4 = st.columns(2)
        with c3:
            exam_date = st.date_input(
                "Exam Date",
                value=date.today() + timedelta(days=30),
                min_value=date.today(),
            )
            daily_hours = st.slider("Daily Study Hours", 1, 10, 3)
        with c4:
            level = st.selectbox(
                "Current Preparation Level",
                ["Beginner", "Average", "Good", "Revision Stage"],
            )

        submitted = st.form_submit_button("Create Account", use_container_width=True)

    if submitted:
        if not all([name, roll, email, password]):
            st.error("Please fill in all fields.")
        elif password != confirm:
            st.error("Passwords do not match.")
        elif len(password) < 6:
            st.error("Password must be at least 6 characters.")
        elif email in st.session_state.users:
            st.error("An account with this email already exists.")
        else:
            st.session_state.users[email] = {
                "name": name,
                "roll": roll,
                "email": email,
                "password": password,
                "semester": semester,
                "exam_date": str(exam_date),
                "daily_hours": daily_hours,
                "level": level,
                "completed_topics": {},
                "quiz_scores": {},
                "study_plan": [],
            }
            st.success(f"Account created for {name}. Please log in.")
            go("login")

    if st.button("Back to Home"):
        go("landing")


# ── 3. Login Page ─────────────────────────────────────────────────────────────
def page_login():
    st.title("Login")

    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", use_container_width=True)

    if submitted:
        if email == "admin@klh.edu" and password == "admin123":
            st.session_state.logged_in = True
            st.session_state.is_admin = True
            st.session_state.current_user = None
            go("admin")
        elif email in st.session_state.users:
            if st.session_state.users[email]["password"] == password:
                st.session_state.logged_in = True
                st.session_state.is_admin = False
                st.session_state.current_user = email
                go("dashboard")
            else:
                st.error("Incorrect password.")
        else:
            st.error("No account found with this email.")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Create Account", use_container_width=True):
            go("signup")
    with c2:
        if st.button("Back to Home", use_container_width=True):
            go("landing")

    st.info("Demo: student@klh.edu / student123  |  Admin: admin@klh.edu / admin123")


# ── 4. Main Dashboard ─────────────────────────────────────────────────────────
def page_dashboard():
    user = get_user()
    r = calculate_readiness(user)
    completed = user.get("completed_topics", {})
    quiz_scores = user.get("quiz_scores", {})

    st.markdown(f"""
    <div class="top-banner">
        <h1>Welcome back, {user['name']}</h1>
        <p>Roll No: {user['roll']} &nbsp;|&nbsp; Semester {user['semester']} &nbsp;|&nbsp;
           Exam in <strong>{r['days_left']}</strong> days &nbsp;|&nbsp; Level: {user['level']}</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Syllabus Done", f"{r['comp_pct']}%")
    col2.metric("Topics Completed", f"{r['done']}/{r['total']}")
    col3.metric("Quiz Average", f"{r['quiz_avg']:.0f}%")
    col4.metric("Exam Readiness", f"{r['readiness']}%")

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("CO-wise Progress")
        for co, info in SYLLABUS.items():
            total = len(info["topics"])
            done = len(completed.get(co, []))
            pct = int(done / total * 100) if total else 0
            st.write(f"**{co}** — {info['title']}")
            st.progress(pct / 100, text=f"{done}/{total} topics ({pct}%)")

    with c2:
        st.subheader("Summary")

        # Weakest CO (lowest quiz score or not attempted)
        all_cos = list(SYLLABUS.keys())
        weak_co = min(all_cos, key=lambda c: quiz_scores.get(c, 50))
        strong_co = max(all_cos, key=lambda c: quiz_scores.get(c, 50))
        weak_score = quiz_scores.get(weak_co, None)
        strong_score = quiz_scores.get(strong_co, None)

        st.markdown(f"""
        <div class="s-card s-card-blue">
            <b>Weakest Area:</b> {weak_co} — {SYLLABUS[weak_co]['title']}<br>
            Quiz score: {f"{weak_score:.0f}%" if weak_score is not None else "Not taken yet"}
        </div>
        <div class="s-card s-card-green">
            <b>Strongest Area:</b> {strong_co} — {SYLLABUS[strong_co]['title']}<br>
            Quiz score: {f"{strong_score:.0f}%" if strong_score is not None else "Not taken yet"}
        </div>
        """, unsafe_allow_html=True)

        # Next pending topic
        st.subheader("What to study next")
        found = False
        for co, info in SYLLABUS.items():
            comp = completed.get(co, [])
            for topic in info["topics"]:
                if topic not in comp:
                    st.info(f"**{topic}** ({co})")
                    found = True
                    break
            if found:
                break
        if not found:
            st.success("All topics completed!")

    st.markdown("---")
    st.subheader("How this project maps to CFAI concepts")
    st.markdown("""
| CFAI Concept | Used in this project |
|---|---|
| Agent model, PEAS (CO1) | The recommendation system acts like an agent with a performance measure (priority score) |
| Search algorithms (CO2) | Algorithm Visualizer runs BFS, DFS, UCS, Greedy, and A* on a sample graph |
| CSP and backtracking (CO3) | CSP Timetable Generator uses constraint logic to assign topics to days |
| Utility functions, decisions (CO4) | Priority Score formula (Difficulty + Importance + Weakness) drives recommendations |
| Probability, uncertainty (CO5) | Exam readiness is a weighted estimate that reflects uncertainty in preparation |
| Hybrid AI, explainability (CO6) | Recommendations include plain-language reasons; limitations are clearly documented |
    """)


# ── 5. Study Planner ──────────────────────────────────────────────────────────
def page_study_planner():
    user = get_user()
    st.title("Study Planner")
    st.write(
        "Generates a personalised day-wise study schedule. "
        "Topics are prioritised by difficulty, exam importance, and your quiz performance."
    )

    try:
        exam_dt = datetime.strptime(user["exam_date"], "%Y-%m-%d").date()
        days_left = (exam_dt - date.today()).days
    except Exception:
        days_left = 30

    c1, c2, c3 = st.columns(3)
    c1.write(f"**Exam Date:** {user['exam_date']}")
    c2.write(f"**Daily Hours:** {user['daily_hours']}")
    c3.write(f"**Days Left:** {days_left}")

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Generate Study Plan", type="primary", use_container_width=True):
            user["study_plan"] = generate_study_plan(user)
            save_user(user)
            st.success("Plan generated.")
            st.rerun()
    with b2:
        if st.button("Reschedule Pending", use_container_width=True):
            user["study_plan"] = generate_study_plan(user)
            save_user(user)
            st.info("Rescheduled.")
            st.rerun()
    with b3:
        if st.button("Reset Plan", use_container_width=True):
            user["study_plan"] = []
            save_user(user)
            st.rerun()

    plan = user.get("study_plan", [])
    if not plan:
        st.info("No study plan yet. Click 'Generate Study Plan' to create one.")
        return

    df = pd.DataFrame(plan)

    st.markdown("---")
    st.subheader("Mark a Topic as Completed")
    pending_topics = [r["Topic"] for r in plan if r["Status"] == "Pending" and not r["Topic"].startswith("[REVISION]")]
    if pending_topics:
        sel = st.selectbox("Select topic:", pending_topics)
        sel_co = next((r["CO"] for r in plan if r["Topic"] == sel), None)
        if st.button("Mark as Completed"):
            # Update completed_topics
            comp = user.get("completed_topics", {})
            if sel_co and sel_co != "All":
                if sel_co not in comp:
                    comp[sel_co] = []
                if sel not in comp[sel_co]:
                    comp[sel_co].append(sel)
            user["completed_topics"] = comp
            # Update plan status
            for row in user["study_plan"]:
                if row["Topic"] == sel:
                    row["Status"] = "Completed"
                    break
            save_user(user)
            st.success(f"'{sel}' marked as completed!")
            st.rerun()

    st.markdown("---")
    st.subheader("Your Study Plan")

    total_rows = len(df)
    pending_count = len(df[df["Status"] == "Pending"])
    done_count = len(df[df["Status"] == "Completed"])
    st.write(f"Total: {total_rows} &nbsp;|&nbsp; Pending: {pending_count} &nbsp;|&nbsp; Completed: {done_count}")

    status_filter = st.multiselect("Filter by status:", ["Pending", "Completed"], default=["Pending", "Completed"])
    co_filter = st.multiselect("Filter by CO:", list(SYLLABUS.keys()) + ["All"], default=list(SYLLABUS.keys()) + ["All"])

    filtered = df[df["Status"].isin(status_filter) & df["CO"].isin(co_filter)]
    st.dataframe(filtered, use_container_width=True, hide_index=True)


# ── 6. Syllabus Dashboard ─────────────────────────────────────────────────────
def page_syllabus():
    user = get_user()
    completed = user.get("completed_topics", {})

    st.title("CFAI Syllabus")
    st.write("CO1 to CO6 topics. Expand any CO to see topics and mark them as completed.")

    for co, info in SYLLABUS.items():
        comp = completed.get(co, [])
        total = len(info["topics"])
        done = len(comp)
        pct = int(done / total * 100) if total else 0

        with st.expander(f"{co} — {info['title']}  ({done}/{total} done)", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Difficulty:** {info['difficulty']}")
            c2.write(f"**Importance:** {info['importance']}")
            c3.write(f"**Progress:** {pct}%")
            st.progress(pct / 100)

            st.write("**Topics:**")
            for topic in info["topics"]:
                if topic in comp:
                    st.markdown(f"<span style='color:green'>✓ {topic}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<span style='color:#555'>○ {topic}</span>", unsafe_allow_html=True)

            pending = [t for t in info["topics"] if t not in comp]
            if pending:
                sel = st.selectbox(f"Mark topic as done ({co}):", ["-- select --"] + pending, key=f"syl_{co}")
                if st.button(f"Mark Done", key=f"btn_{co}"):
                    if sel != "-- select --":
                        if co not in completed:
                            completed[co] = []
                        completed[co].append(sel)
                        user["completed_topics"] = completed
                        save_user(user)
                        st.success(f"'{sel}' marked as completed!")
                        st.rerun()
            else:
                st.success("All topics in this CO are done!")


# ── 7. Progress Tracking ──────────────────────────────────────────────────────
def page_progress():
    user = get_user()
    completed = user.get("completed_topics", {})
    quiz_scores = user.get("quiz_scores", {})

    st.title("Progress Tracking")

    total = sum(len(SYLLABUS[co]["topics"]) for co in SYLLABUS)
    done = sum(len(completed.get(co, [])) for co in SYLLABUS)
    pct = int(done / total * 100) if total else 0

    st.subheader("Overall Syllabus Progress")
    st.progress(pct / 100, text=f"{done} of {total} topics done ({pct}%)")

    c1, c2, c3 = st.columns(3)
    c1.metric("Completed", done)
    c2.metric("Remaining", total - done)
    avg = sum(quiz_scores.values()) / len(quiz_scores) if quiz_scores else 0
    c3.metric("Quiz Average", f"{avg:.0f}%")

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("CO-wise Completion")
        for co, info in SYLLABUS.items():
            t = len(info["topics"])
            d = len(completed.get(co, []))
            p = int(d / t * 100) if t else 0
            st.write(f"**{co}** — {info['title']}")
            st.progress(p / 100, text=f"{d}/{t} ({p}%)")

    with c2:
        st.subheader("Quiz Scores by CO")
        for co in SYLLABUS:
            s = quiz_scores.get(co, None)
            if s is not None:
                color = "green" if s >= 70 else ("orange" if s >= 40 else "red")
                st.markdown(f"**{co}:** <span style='color:{color}'>{s:.0f}%</span>", unsafe_allow_html=True)
                st.progress(s / 100)
            else:
                st.write(f"**{co}:** Not attempted yet")

    st.markdown("---")
    st.subheader("CO-wise Completion Chart")

    cos = list(SYLLABUS.keys())
    comp_pcts = [
        int(len(completed.get(co, [])) / len(SYLLABUS[co]["topics"]) * 100)
        for co in cos
    ]
    bar_colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336", "#00BCD4"]

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(cos, comp_pcts, color=bar_colors, width=0.55)
    ax.set_ylabel("Completion (%)")
    ax.set_title("Syllabus Completion by CO")
    ax.set_ylim(0, 115)
    for b, v in zip(bars, comp_pcts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v}%", ha="center", va="bottom", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close()

    if quiz_scores:
        st.subheader("Quiz Score Chart")
        qs_cos = list(quiz_scores.keys())
        qs_vals = list(quiz_scores.values())
        qs_colors = ["green" if v >= 70 else ("orange" if v >= 40 else "red") for v in qs_vals]

        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.bar(qs_cos, qs_vals, color=qs_colors, width=0.55)
        ax2.axhline(70, color="green", linestyle="--", alpha=0.6, label="Good (70%)")
        ax2.axhline(40, color="orange", linestyle="--", alpha=0.6, label="Average (40%)")
        ax2.set_ylabel("Score (%)")
        ax2.set_title("Quiz Scores by CO")
        ax2.set_ylim(0, 115)
        ax2.legend(fontsize=8)
        ax2.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig2)
        plt.close()


# ── 8. Quiz Dashboard ─────────────────────────────────────────────────────────
def page_quiz():
    user = get_user()
    st.title("Quiz")
    st.write("Select a CO and answer the MCQ questions. Results show correct answers and what to revise.")

    # ── Quiz selection screen ──────────────────────────────────────────────
    if not st.session_state.quiz_active:
        st.subheader("Choose a CO to test yourself:")
        quiz_scores = user.get("quiz_scores", {})
        cols = st.columns(3)
        for i, co in enumerate(SYLLABUS):
            with cols[i % 3]:
                s = quiz_scores.get(co, None)
                label = f"{co}\n{SYLLABUS[co]['title']}\n{f'Last: {s:.0f}%' if s else 'Not attempted'}"
                if st.button(label, use_container_width=True, key=f"start_{co}"):
                    st.session_state.quiz_active = True
                    st.session_state.quiz_co = co
                    st.session_state.quiz_submitted = False
                    # Clear previous answers from session state
                    for k in list(st.session_state.keys()):
                        if k.startswith("qa_"):
                            del st.session_state[k]
                    st.rerun()
        return

    # ── Quiz in progress ───────────────────────────────────────────────────
    co = st.session_state.quiz_co
    questions = QUIZ_QUESTIONS.get(co, [])

    st.subheader(f"Quiz: {co} — {SYLLABUS[co]['title']}")
    st.write(f"{len(questions)} questions")

    if not st.session_state.quiz_submitted:
        for i, q in enumerate(questions):
            st.markdown(f"**Q{i + 1}: {q['q']}**")
            st.radio(
                "",
                q["options"],
                key=f"qa_{co}_{i}",
                index=None,
                label_visibility="collapsed",
            )
            st.write("")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Submit Quiz", type="primary", use_container_width=True):
                # Check all answered
                unanswered = [i for i in range(len(questions)) if st.session_state.get(f"qa_{co}_{i}") is None]
                if unanswered:
                    st.warning(f"Please answer all questions. Unanswered: Q{[u+1 for u in unanswered]}")
                else:
                    st.session_state.quiz_submitted = True
                    st.rerun()
        with c2:
            if st.button("Cancel", use_container_width=True):
                st.session_state.quiz_active = False
                st.rerun()

    else:
        # ── Results ────────────────────────────────────────────────────────
        correct = 0
        wrong_topics = []
        results = []

        for i, q in enumerate(questions):
            ans_text = st.session_state.get(f"qa_{co}_{i}", None)
            user_idx = q["options"].index(ans_text) if ans_text in q["options"] else -1
            is_ok = user_idx == q["answer"]
            if is_ok:
                correct += 1
            else:
                wrong_topics.append(q["topic"])
            results.append({"q": q, "user_idx": user_idx, "is_ok": is_ok})

        score_pct = correct / len(questions) * 100

        # Save score
        user_data = get_user()
        user_data["quiz_scores"][co] = score_pct
        save_user(user_data)

        score_color = "#4CAF50" if score_pct >= 70 else ("#FF9800" if score_pct >= 40 else "#F44336")
        st.markdown(f"""
        <div style="background:{score_color};color:white;padding:22px;border-radius:8px;text-align:center;margin-bottom:18px;">
            <h2 style="margin:0;">{correct} / {len(questions)} Correct — {score_pct:.0f}%</h2>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("Question Review")
        for r in results:
            q = r["q"]
            bg = "#e8f5e9" if r["is_ok"] else "#ffebee"
            icon = "✓" if r["is_ok"] else "✗"
            user_ans = q["options"][r["user_idx"]] if r["user_idx"] >= 0 else "Not answered"
            st.markdown(f"""
            <div style="background:{bg};border-radius:6px;padding:12px;margin:6px 0;">
                <strong>{icon} {q['q']}</strong><br>
                Your answer: {user_ans}<br>
                Correct answer: <strong>{q['options'][q['answer']]}</strong>
            </div>
            """, unsafe_allow_html=True)

        if wrong_topics:
            st.subheader("Topics to Revise")
            for t in set(wrong_topics):
                st.write(f"- {t}")

        if st.button("Back to Quiz Selection", use_container_width=True):
            st.session_state.quiz_active = False
            st.session_state.quiz_submitted = False
            for k in list(st.session_state.keys()):
                if k.startswith("qa_"):
                    del st.session_state[k]
            st.rerun()


# ── 9. AI Recommendation Dashboard ───────────────────────────────────────────
def page_recommendation():
    user = get_user()
    completed = user.get("completed_topics", {})
    quiz_scores = user.get("quiz_scores", {})

    st.title("Recommendations")
    st.write(
        "The next topic to study is suggested using a simple priority formula. "
        "This is rule-based logic, not machine learning — it mimics utility-based decision making from CO4."
    )

    with st.expander("How the formula works"):
        st.write(
            "**Priority Score = Difficulty + Importance + (Weakness × 3) − Confidence**\n\n"
            "- Difficulty: Medium=2, Hard=3, Very Hard=4\n"
            "- Importance: High=3, Very High=4\n"
            "- Weakness: (100 − quiz_score) / 100  (higher score = lower weakness)\n"
            "- Confidence: quiz_score / 100\n\n"
            "Higher priority score → study this topic sooner."
        )

    recs = []
    for co, info in SYLLABUS.items():
        comp = completed.get(co, [])
        qs = quiz_scores.get(co, 50)
        weakness = max(0, (100 - qs) / 100)
        confidence = qs / 100
        diff_val = {"Medium": 2, "Hard": 3, "Very Hard": 4}.get(info["difficulty"], 2)
        imp_val = {"High": 3, "Very High": 4}.get(info["importance"], 3)

        for topic in info["topics"]:
            if topic not in comp:
                score = diff_val + imp_val + weakness * 3 - confidence
                parts = []
                if qs < 50:
                    parts.append(f"your {co} quiz score is low ({qs:.0f}%)")
                if info["difficulty"] in ["Hard", "Very Hard"]:
                    parts.append(f"it is a {info['difficulty'].lower()} topic")
                if info["importance"] == "Very High":
                    parts.append("it is very important for the exam")
                parts.append("it has not been completed yet")
                reason = "Recommended because " + ", ".join(parts) + "."

                recs.append(
                    {
                        "CO": co,
                        "Topic": topic,
                        "Priority Score": round(score, 2),
                        "Difficulty": info["difficulty"],
                        "Importance": info["importance"],
                        "Reason": reason,
                    }
                )

    if not recs:
        st.success("You have completed all topics. Well done!")
        return

    recs.sort(key=lambda x: -x["Priority Score"])

    top = recs[0]
    st.subheader("Top Recommendation Right Now")
    st.markdown(f"""
    <div class="s-card s-card-blue" style="padding:20px;">
        <h3 style="margin:0 0 6px 0;">{top['Topic']}</h3>
        <div style="color:#555;margin-bottom:8px;">{top['CO']} &nbsp;|&nbsp; Difficulty: {top['Difficulty']} &nbsp;|&nbsp; Importance: {top['Importance']}</div>
        <div><strong>Priority Score: {top['Priority Score']}</strong></div>
        <div style="margin-top:8px;font-style:italic;color:#444;">{top['Reason']}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Top 2 Recommendations per CO")
    for co in SYLLABUS:
        co_recs = [r for r in recs if r["CO"] == co][:2]
        if co_recs:
            with st.expander(f"{co} — {SYLLABUS[co]['title']}"):
                for r in co_recs:
                    st.markdown(f"**{r['Topic']}** (Score: {r['Priority Score']})")
                    st.markdown(f"*{r['Reason']}*")
                    st.markdown("---")

    st.subheader("All Pending Topics Ranked")
    df = pd.DataFrame(recs)[["CO", "Topic", "Priority Score", "Difficulty", "Importance"]]
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)


# ── 10. Exam Readiness ────────────────────────────────────────────────────────
def page_exam_readiness():
    user = get_user()
    r = calculate_readiness(user)
    quiz_scores = user.get("quiz_scores", {})
    completed = user.get("completed_topics", {})

    st.title("Exam Readiness")
    st.write(
        "This is an estimate based on your syllabus completion, quiz scores, and time remaining. "
        "It is not a guarantee of exam performance."
    )

    pct = r["readiness"]

    if pct <= 40:
        status, color = "Not Ready", "#F44336"
        suggestion = "You need significant effort. Start with high-priority topics and take at least one quiz per CO."
    elif pct <= 70:
        status, color = "Needs More Revision", "#FF9800"
        suggestion = "You have some preparation done but need to cover weak areas and retake quizzes."
    elif pct <= 90:
        status, color = "Good Preparation", "#4CAF50"
        suggestion = "You are well-prepared. Focus the remaining time on your weakest COs and do a final revision."
    else:
        status, color = "Exam Ready", "#2196F3"
        suggestion = "Excellent preparation. Review your notes and stay calm before the exam."

    st.markdown(f"""
    <div style="background:{color};color:white;padding:30px;border-radius:10px;text-align:center;margin-bottom:20px;">
        <div style="font-size:3.5em;font-weight:bold;margin:0;">{pct}%</div>
        <div style="font-size:1.4em;margin-top:8px;">{status}</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Syllabus Done", f"{r['comp_pct']}%")
    c2.metric("Quiz Average", f"{r['quiz_avg']:.0f}%")
    c3.metric("Days Left", r["days_left"])
    c4.metric("Topics Done", f"{r['done']}/{r['total']}")

    st.info(suggestion)

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Weak Areas (quiz < 60%)")
        found = False
        for co in SYLLABUS:
            s = quiz_scores.get(co, None)
            if s is None or s < 60:
                tag = f"{s:.0f}% quiz" if s is not None else "quiz not taken"
                st.write(f"- **{co}** ({tag})")
                found = True
        if not found:
            st.write("No weak areas found — all quiz scores are above 60%!")

    with c2:
        st.subheader("Strong Areas (quiz ≥ 70%)")
        found = False
        for co in SYLLABUS:
            s = quiz_scores.get(co, None)
            if s is not None and s >= 70:
                st.write(f"- **{co}** ({s:.0f}%)")
                found = True
        if not found:
            st.write("No strong areas identified yet. Take quizzes to see your strengths.")

    st.markdown("---")
    st.subheader("Readiness Breakdown Chart")
    cats = ["Syllabus\nCompletion", "Quiz\nAverage", "Time\nFactor", "Overall\nReadiness"]
    vals = [r["comp_pct"], r["quiz_avg"], r["time_score"], pct]
    colors = ["#2196F3", "#4CAF50", "#FF9800", color]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(cats, vals, color=colors, width=0.5)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Score (%)")
    ax.set_title("Exam Readiness Breakdown")
    ax.spines[["top", "right"]].set_visible(False)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v:.0f}%", ha="center", va="bottom")
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Suggested Focus for Final Revision")
    for co in SYLLABUS:
        s = quiz_scores.get(co, 0)
        if s < 60:
            comp = completed.get(co, [])
            pending = [t for t in SYLLABUS[co]["topics"] if t not in comp][:2]
            if pending:
                st.write(f"**{co}:** Focus on — {', '.join(pending)}")

    st.caption(
        "Note: Readiness is an estimate. Formula: 40% syllabus + 40% quiz average + 20% time factor. "
        "It does not predict actual exam performance."
    )


# ── 11. Notes Dashboard ───────────────────────────────────────────────────────
def page_notes():
    st.title("Study Notes")
    st.write("Quick-reference notes for all major CFAI topics. Useful for last-minute revision.")

    co_filter = st.selectbox("Filter by CO:", ["All"] + list(SYLLABUS.keys()))

    for topic, note in NOTES.items():
        if co_filter != "All" and note["co"] != co_filter:
            continue
        with st.expander(f"{topic}  [{note['co']}]"):
            st.markdown(f"**Definition:**  {note['definition']}")
            st.markdown("**Key Points:**")
            for pt in note["key_points"]:
                st.write(f"- {pt}")
            st.markdown(f"**Example:**  {note['example']}")
            st.markdown(
                f"<div class='s-card s-card-orange' style='margin-top:8px;'>"
                f"<strong>Exam Hint:</strong> {note['exam_hint']}</div>",
                unsafe_allow_html=True,
            )


# ── 12. Algorithm Visualizer ──────────────────────────────────────────────────
def page_algorithm_visualizer():
    st.title("Algorithm Visualizer")
    st.write(
        "Select an algorithm, a start node, and a goal node. "
        "The visualizer shows the order nodes were visited and the final path found."
    )

    st.subheader("Graph Details")
    st.markdown("""
**Nodes:** A, B, C, D, E, F, G  
**Edges and costs:** A–B:1, A–C:4, B–D:2, B–E:5, C–F:3, D–G:3, E–G:1, F–G:2  
**Heuristic h(n) to G:** A=6, B=4, C=5, D=2, E=1, F=3, G=0
    """)

    c1, c2, c3 = st.columns(3)
    with c1:
        algo = st.selectbox("Algorithm:", ["BFS", "DFS", "UCS", "Greedy Search", "A*"])
    with c2:
        start = st.selectbox("Start Node:", GRAPH_NODES, index=0)
    with c3:
        goal = st.selectbox("Goal Node:", GRAPH_NODES, index=len(GRAPH_NODES) - 1)

    algo_descriptions = {
        "BFS": "BFS explores level by level using a queue. It finds the fewest-hops path but does not consider edge weights.",
        "DFS": "DFS goes deep first using a stack. It is memory-efficient but not guaranteed to find the shortest path.",
        "UCS": "UCS expands the cheapest cumulative path. Optimal for weighted graphs. Uses a priority queue ordered by g(n).",
        "Greedy Search": "Greedy picks the node closest to the goal by heuristic h(n) only. Fast but may miss the optimal path.",
        "A*": "A* combines g(n) (actual cost) and h(n) (heuristic) as f(n) = g(n) + h(n). Optimal when heuristic is admissible.",
    }

    if st.button("Run", type="primary", use_container_width=True):
        if start == goal:
            st.warning("Start and goal are the same.")
            return

        if algo == "BFS":
            visited, path, cost = bfs(GRAPH, start, goal)
        elif algo == "DFS":
            visited, path, cost = dfs(GRAPH, start, goal)
        elif algo == "UCS":
            visited, path, cost = ucs(GRAPH, start, goal)
        elif algo == "Greedy Search":
            visited, path, cost = greedy(GRAPH, start, goal, HEURISTICS)
        else:
            visited, path, cost = astar(GRAPH, start, goal, HEURISTICS)

        st.markdown("---")

        c1, c2, c3 = st.columns(3)
        c1.metric("Nodes Visited", len(visited))
        c2.metric("Path", " → ".join(path) if path else "No path found")
        c3.metric("Total Cost", cost if cost != float("inf") else "—")

        st.info(f"**{algo}:** {algo_descriptions[algo]}")

        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Visited Order")
            visit_df = pd.DataFrame({"Step": range(1, len(visited) + 1), "Node": visited})
            st.dataframe(visit_df, use_container_width=True, hide_index=True)

        with c2:
            if path and len(path) > 1:
                st.subheader("Path Details")
                path_rows = []
                for i in range(len(path) - 1):
                    path_rows.append({
                        "From": path[i],
                        "To": path[i + 1],
                        "Edge Cost": GRAPH[path[i]][path[i + 1]],
                        "h(To)": HEURISTICS.get(path[i + 1], 0),
                    })
                st.dataframe(pd.DataFrame(path_rows), use_container_width=True, hide_index=True)

        st.subheader("Graph")
        fig = draw_graph(visited, path if path else [], start, goal)
        fig.suptitle(f"{algo}: {start} → {goal}", fontsize=12, y=1.01)
        st.pyplot(fig)
        plt.close()


# ── 13. CSP Timetable Dashboard ───────────────────────────────────────────────
def page_csp_timetable():
    user = get_user()
    completed = user.get("completed_topics", {})
    quiz_scores = user.get("quiz_scores", {})

    st.title("CSP Timetable Generator")
    st.write(
        "Generates a study timetable using constraint satisfaction logic. "
        "This is a simplified demonstration of CO3 concepts — it is not a full backtracking CSP solver."
    )

    st.subheader("Constraints applied")
    st.markdown("""
- **C1:** Daily study hours must not exceed your set limit.
- **C2:** Two high-difficulty topics (Hard / Very Hard) cannot be on the same day.
- **C3:** Topics from weak COs (quiz score < 60%) appear twice for extra revision.
- **C4:** The last 3 days before the exam are reserved for revision.
- **C5:** All COs should be started before the exam date.
    """)

    try:
        exam_dt = datetime.strptime(user["exam_date"], "%Y-%m-%d").date()
        days_left = (exam_dt - date.today()).days
    except Exception:
        days_left = 0

    if days_left <= 0:
        st.error("Exam date has passed or is too close. Please update your exam date.")
        return

    if st.button("Generate CSP Timetable", type="primary", use_container_width=True):
        all_tasks = []
        for co, info in SYLLABUS.items():
            comp = completed.get(co, [])
            qs = quiz_scores.get(co, 50)
            is_weak = qs < 60
            high_diff = info["difficulty"] in ["Hard", "Very Hard"]
            est = {"Medium": 1.0, "Hard": 1.5, "Very Hard": 2.0}.get(info["difficulty"], 1.0)

            for topic in info["topics"]:
                if topic not in comp:
                    all_tasks.append(
                        {
                            "co": co, "topic": topic,
                            "high_diff": high_diff, "is_weak": is_weak,
                            "est": est, "difficulty": info["difficulty"],
                        }
                    )

        # Weak topics get a second appearance (C3)
        extra = [
            {**t, "topic": f"[WEAK REVISION] {t['topic']}", "is_weak": True}
            for t in all_tasks if t["is_weak"]
        ][:4]
        all_tasks = all_tasks + extra

        timetable = []
        constraint_log = []
        cur_date = date.today()
        day_tasks, hours_used, day_has_hard = [], 0.0, False

        for task in all_tasks:
            if cur_date >= exam_dt - timedelta(days=3):
                break

            # C1: daily hour limit
            if hours_used + task["est"] > user["daily_hours"]:
                if day_tasks:
                    timetable.append({"date": cur_date, "tasks": day_tasks.copy()})
                cur_date += timedelta(days=1)
                day_tasks, hours_used, day_has_hard = [], 0.0, False
                if cur_date >= exam_dt - timedelta(days=3):
                    break

            # C2: no two hard topics same day
            if task["high_diff"] and day_has_hard:
                constraint_log.append(
                    f"C2: '{task['topic']}' moved to next day — another hard topic already on {cur_date.strftime('%d %b')}"
                )
                if day_tasks:
                    timetable.append({"date": cur_date, "tasks": day_tasks.copy()})
                cur_date += timedelta(days=1)
                day_tasks, hours_used, day_has_hard = [], 0.0, False
                if cur_date >= exam_dt - timedelta(days=3):
                    break

            day_tasks.append(task)
            hours_used += task["est"]
            if task["high_diff"]:
                day_has_hard = True

        if day_tasks:
            timetable.append({"date": cur_date, "tasks": day_tasks})

        # C4: revision days (last 3 days)
        rev_topics = ["A* Search", "CSP Modeling", "Bayes Rule", "Minimax Algorithm", "PEAS Framework", "Hybrid Architecture: Rule + Search + Probabilistic"]
        rev_start = exam_dt - timedelta(days=3)
        for i in range(3):
            rd = rev_start + timedelta(days=i)
            rts = rev_topics[i * 2: (i + 1) * 2]
            timetable.append(
                {
                    "date": rd,
                    "tasks": [
                        {"co": "All", "topic": f"[REVISION] {t}", "difficulty": "Review", "is_weak": False, "high_diff": False}
                        for t in rts
                    ],
                }
            )

        st.markdown("---")
        st.subheader("Generated Timetable")
        rows = []
        for entry in timetable:
            for task in entry["tasks"]:
                rows.append(
                    {
                        "Date": entry["date"].strftime("%d %b %Y (%a)"),
                        "CO": task["co"],
                        "Topic": task["topic"],
                        "Difficulty": task["difficulty"],
                        "Weak/Revision": "Yes" if task["is_weak"] else ("Revision" if "REVISION" in task["topic"] else "No"),
                    }
                )

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No pending topics to schedule.")

        if constraint_log:
            st.markdown("---")
            st.subheader("Constraint Decisions Made")
            for entry in constraint_log:
                st.write(f"- {entry}")

        st.markdown("---")
        st.subheader("Connection to CO3")
        st.write(
            "In this timetable, each **day** is a CSP variable. "
            "The **topics assigned** are the values. "
            "The rules above are the **constraints**. "
            "In a real CSP solver, backtracking would be used if no valid assignment is found. "
            "Here we use a greedy forward approach with simple constraint checks."
        )


# ── 14. Revision Dashboard ────────────────────────────────────────────────────
def page_revision():
    user = get_user()
    completed = user.get("completed_topics", {})
    quiz_scores = user.get("quiz_scores", {})

    st.title("Revision Plan")

    try:
        exam_dt = datetime.strptime(user["exam_date"], "%Y-%m-%d").date()
        days_left = (exam_dt - date.today()).days
    except Exception:
        days_left = 30

    if days_left <= 3:
        st.warning(f"Exam is in {days_left} days. Focus on revision only.")
    else:
        st.write(f"Exam in **{days_left} days**. Here is what to prioritise for revision.")

    st.subheader("Weak Topics from Quiz")
    found = False
    for co in SYLLABUS:
        s = quiz_scores.get(co, None)
        if s is not None and s < 70:
            comp = completed.get(co, [])
            pending = [t for t in SYLLABUS[co]["topics"] if t not in comp][:3]
            if pending:
                st.markdown(f"**{co}** (Score: {s:.0f}%) — review:")
                for t in pending:
                    st.write(f"  - {t}")
                found = True
    if not found:
        st.write("No obvious weak topics. Take quizzes if you haven't already.")

    st.markdown("---")
    st.subheader("High-Priority Topics — Do Not Skip")

    must_do = [
        ("CO1", "PEAS Framework"),
        ("CO1", "Problem Formulation: State, Action, Transition, Cost"),
        ("CO2", "A* Search"),
        ("CO2", "BFS and DFS"),
        ("CO3", "CSP Modeling"),
        ("CO3", "MRV Heuristic"),
        ("CO4", "Minimax Algorithm"),
        ("CO4", "Alpha-Beta Pruning"),
        ("CO5", "Bayes Rule"),
        ("CO5", "Bayesian Networks: CPT"),
        ("CO6", "Explainable Reasoning Traces"),
        ("CO6", "Hybrid Architecture: Rule + Search + Probabilistic"),
    ]

    c1, c2 = st.columns(2)
    for i, (co, topic) in enumerate(must_do):
        comp = completed.get(co, [])
        # partial match since some topic names may differ slightly
        done = any(topic in t for t in comp)
        color = "green" if done else "orange"
        status = "Done" if done else "Pending"
        with c1 if i % 2 == 0 else c2:
            st.markdown(f"<span style='color:{color}'>● [{co}] {topic} — {status}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Last 3 Days Revision Schedule")

    last3 = {
        "Day 1 (3 days before)": [
            "A* Search — trace f(n)=g(n)+h(n) on paper",
            "Bayes Rule — practice with numbers",
            "Bayesian Networks: CPT — read a CPT table",
        ],
        "Day 2 (2 days before)": [
            "CSP Modeling — write variables/domains/constraints",
            "Minimax Algorithm — draw a game tree",
            "Alpha-Beta Pruning — trace α and β updates",
        ],
        "Day 3 (1 day before)": [
            "PEAS Framework — write for 3 different agents",
            "Explainable Reasoning Traces — give an example",
            "Quick scan of all formulas and key definitions",
        ],
    }

    for day, topics in last3.items():
        with st.expander(day):
            for t in topics:
                st.write(f"- {t}")

    st.markdown("---")
    st.subheader("Pending Topics by CO")
    for co, info in SYLLABUS.items():
        comp = completed.get(co, [])
        pending = [t for t in info["topics"] if t not in comp]
        if pending:
            with st.expander(f"{co} — {len(pending)} pending"):
                for t in pending:
                    st.write(f"- {t}")


# ── 15. Admin Dashboard ───────────────────────────────────────────────────────
def page_admin():
    st.title("Admin Panel")
    st.write("Logged in as admin. Note: changes are session-only and reset when the app restarts.")

    tab1, tab2, tab3, tab4 = st.tabs(["Students", "Syllabus", "Quiz Questions", "Reports"])

    with tab1:
        st.subheader("All Registered Students")
        rows = []
        for email, s in st.session_state.users.items():
            qs = s.get("quiz_scores", {})
            avg = sum(qs.values()) / len(qs) if qs else 0
            comp = s.get("completed_topics", {})
            done = sum(len(v) for v in comp.values())
            total = sum(len(SYLLABUS[co]["topics"]) for co in SYLLABUS)
            rows.append(
                {
                    "Name": s["name"],
                    "Roll": s["roll"],
                    "Email": email,
                    "Semester": s["semester"],
                    "Level": s["level"],
                    "Topics Done": f"{done}/{total}",
                    "Quiz Avg": f"{avg:.0f}%",
                    "Exam Date": s["exam_date"],
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.write("No students registered.")

        st.subheader("Reset Student Progress")
        emails = list(st.session_state.users.keys())
        if emails:
            sel_email = st.selectbox("Select student:", emails)
            if st.button("Reset Progress", type="primary"):
                st.session_state.users[sel_email]["completed_topics"] = {}
                st.session_state.users[sel_email]["quiz_scores"] = {}
                st.session_state.users[sel_email]["study_plan"] = []
                st.success(f"Progress reset for {sel_email}.")

    with tab2:
        st.subheader("Syllabus Overview")
        for co, info in SYLLABUS.items():
            with st.expander(f"{co} — {info['title']}"):
                for t in info["topics"]:
                    st.write(f"- {t}")

        st.subheader("Add Topic (session-only)")
        new_co = st.selectbox("CO:", list(SYLLABUS.keys()), key="admin_co")
        new_topic = st.text_input("Topic Name:")
        if st.button("Add Topic"):
            if new_topic.strip():
                SYLLABUS[new_co]["topics"].append(new_topic.strip())
                st.success(f"Added '{new_topic}' to {new_co}")
            else:
                st.warning("Topic name cannot be empty.")

    with tab3:
        st.subheader("View Quiz Questions")
        view_co = st.selectbox("CO:", list(QUIZ_QUESTIONS.keys()), key="admin_view_co")
        for i, q in enumerate(QUIZ_QUESTIONS.get(view_co, [])):
            st.write(f"**Q{i+1}:** {q['q']}")
            st.write(f"Correct: {q['options'][q['answer']]}")
            st.write("---")

        st.subheader("Add Quiz Question (session-only)")
        add_co = st.selectbox("CO:", list(QUIZ_QUESTIONS.keys()), key="admin_add_co")
        q_text = st.text_input("Question text:")
        opt_a = st.text_input("Option A:")
        opt_b = st.text_input("Option B:")
        opt_c = st.text_input("Option C:")
        opt_d = st.text_input("Option D:")
        correct_opt = st.selectbox("Correct Option:", ["A", "B", "C", "D"])
        topic_ref = st.text_input("Topic (for reference):")

        if st.button("Add Question"):
            if q_text and opt_a and opt_b and opt_c and opt_d:
                idx = ["A", "B", "C", "D"].index(correct_opt)
                QUIZ_QUESTIONS[add_co].append(
                    {
                        "q": q_text,
                        "options": [opt_a, opt_b, opt_c, opt_d],
                        "answer": idx,
                        "topic": topic_ref,
                    }
                )
                st.success("Question added.")
            else:
                st.warning("Please fill in all fields.")

    with tab4:
        st.subheader("Weak Topic Report")
        report = {}
        for email, s in st.session_state.users.items():
            for co, score in s.get("quiz_scores", {}).items():
                if score < 60:
                    if co not in report:
                        report[co] = []
                    report[co].append({"Student": s["name"], "Email": email, "Score": f"{score:.0f}%"})

        if report:
            for co, entries in report.items():
                st.write(f"**{co}** — students with score below 60%:")
                st.dataframe(pd.DataFrame(entries), use_container_width=True, hide_index=True)
        else:
            st.write("No students have quiz scores below 60% yet, or no quizzes have been taken.")


# ── 16. Limitations Page ──────────────────────────────────────────────────────
def page_limitations():
    st.title("Project Limitations and Notes")
    st.write(
        "This section documents what this project does and does not do. "
        "Knowing the limitations of your own work is an important part of honest engineering."
    )

    st.subheader("Current Limitations")
    items = [
        "The recommendation system uses a rule-based priority formula, not real machine learning or a trained model.",
        "All data (user accounts, progress, quiz scores) is stored in session_state and resets when the app is restarted. "
        "To make it permanent, JSON file storage would need to be added.",
        "The exam readiness score is a simple weighted estimate, not a statistically validated predictor.",
        "The algorithm visualizer only works on a small fixed graph. It does not support user-defined graphs.",
        "The CSP timetable uses a greedy forward approach, not a complete backtracking solver.",
        "Passwords are stored in plain text in session_state. A real system would use hashing.",
        "Quiz questions are hand-written and limited in number. A larger randomised bank would be better.",
        "The study plan does not auto-update when topics are completed — it must be regenerated manually.",
    ]
    for item in items:
        st.write(f"- {item}")

    st.subheader("Possible Future Enhancements")
    enhancements = [
        "Save user data to a JSON file so progress is not lost on restart.",
        "Use a real probabilistic model (e.g., logistic regression) for better readiness prediction.",
        "Add more quiz questions with a question bank stored in a separate file.",
        "Allow users to add their own graphs in the algorithm visualizer.",
        "Implement proper backtracking CSP with arc consistency for the timetable.",
        "Add password hashing using hashlib or bcrypt.",
        "Send email reminders for exam dates using smtplib.",
        "Add a group study mode for multiple students to collaborate.",
    ]
    for e in enhancements:
        st.write(f"- {e}")

    st.subheader("CO-wise Concept Mapping")
    st.markdown("""
| CFAI CO | Concept | Used in this project |
|---|---|---|
| CO1 | Agent model, PEAS, problem formulation, Python data structures | Recommendation system acts as an agent; priority queue used internally |
| CO2 | Search algorithms: BFS, DFS, UCS, Greedy, A* | Algorithm Visualizer (direct implementation) |
| CO3 | CSP modeling, backtracking, constraint propagation | CSP Timetable Generator |
| CO4 | Utility functions, decision-making under limits | Priority Score formula drives all recommendations |
| CO5 | Probability, Bayes, uncertainty | Exam readiness score is a weighted probabilistic estimate |
| CO6 | Hybrid AI, explainability, ethics, limitations | Recommendations give reasons; this limitations page itself |
    """)

    st.subheader("Viva Explanation (Simple Version)")
    st.write(
        "This project is a study planning tool for CFAI students. "
        "It has six main ideas from the course built into it:"
    )
    st.write(
        "1. The recommendation system works like an agent (CO1) — it looks at what topics are pending, "
        "how difficult they are, and how well the student did in quizzes, then suggests what to study next.\n\n"
        "2. The algorithm visualizer (CO2) directly runs BFS, DFS, UCS, Greedy, and A* on a 7-node graph and shows which nodes were visited.\n\n"
        "3. The CSP timetable (CO3) assigns topics to days while checking constraints like 'no two hard topics on the same day'.\n\n"
        "4. The priority score formula (CO4) is inspired by utility functions — it scores each pending topic and picks the best one.\n\n"
        "5. The exam readiness score (CO5) is a simple probability-style estimate based on three weighted factors — completion, quiz average, and time left.\n\n"
        "6. The recommendations page gives plain-language reasons for every suggestion, which is a basic form of explainable AI (CO6). "
        "The limitations page also covers the ethics and honest assessment of what the project can and cannot do."
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR NAVIGATION
# ═══════════════════════════════════════════════════════════════════════════════

def show_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="background:#1a1a2e;color:white;padding:14px;border-radius:8px;text-align:center;margin-bottom:12px;">
            <div style="font-weight:bold;font-size:1em;">KLH University</div>
            <div style="font-size:0.8em;color:#aaa;">CFAI Study Planner</div>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.is_admin:
            st.write("Logged in as **Admin**")
        else:
            user = get_user()
            if user:
                st.write(f"**{user['name']}**")
                st.write(f"Roll: {user['roll']}")

        st.markdown("---")

        if not st.session_state.is_admin:
            nav_items = [
                ("dashboard",    "Main Dashboard"),
                ("planner",      "Study Planner"),
                ("syllabus",     "Syllabus"),
                ("progress",     "Progress Tracking"),
                ("quiz",         "Quiz"),
                ("recommendation","Recommendations"),
                ("readiness",    "Exam Readiness"),
                ("notes",        "Notes"),
                ("visualizer",   "Algorithm Visualizer"),
                ("csp",          "CSP Timetable"),
                ("revision",     "Revision Plan"),
                ("limitations",  "Limitations"),
            ]
            for key, label in nav_items:
                active = st.session_state.page == key
                btn_type = "primary" if active else "secondary"
                if st.button(label, use_container_width=True, key=f"nav_{key}", type=btn_type):
                    go(key)
        else:
            if st.button("Admin Dashboard", use_container_width=True, type="primary"):
                go("admin")

        st.markdown("---")
        if st.button("Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.is_admin = False
            st.session_state.current_user = None
            st.session_state.quiz_active = False
            go("landing")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN ROUTER
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    init_session()

    if not st.session_state.logged_in:
        # Public pages — no sidebar
        p = st.session_state.page
        if p == "signup":
            page_signup()
        elif p == "login":
            page_login()
        else:
            page_landing()
        return

    # Logged in — render sidebar and route to current page
    show_sidebar()

    if st.session_state.is_admin:
        page_admin()
        return

    page_map = {
        "dashboard":      page_dashboard,
        "planner":        page_study_planner,
        "syllabus":       page_syllabus,
        "progress":       page_progress,
        "quiz":           page_quiz,
        "recommendation": page_recommendation,
        "readiness":      page_exam_readiness,
        "notes":          page_notes,
        "visualizer":     page_algorithm_visualizer,
        "csp":            page_csp_timetable,
        "revision":       page_revision,
        "limitations":    page_limitations,
    }

    current_page = st.session_state.get("page", "dashboard")
    render_fn = page_map.get(current_page, page_dashboard)
    render_fn()


if __name__ == "__main__":
    main()