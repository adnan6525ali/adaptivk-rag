# AdaptiveK-RAG — Step 2: RL Agents for Retrieval-Depth Selection

## Overview
This project trains Reinforcement Learning (RL) agents to dynamically select the optimal number of retrieved passages (k) in a Retrieval-Augmented Generation (RAG) pipeline. It compares multi-armed bandits (LinUCB) and policy gradient methods (PPO) against a multi-step RL Cascade using Fitted Q-Iteration (FQI), along with traditional baselines.

## Project Structure
- `notebooks/`: Contains the main Jupyter Notebooks.
- `results/tables/`: CSV outputs of the main results, lambda sweep, ablations, and significance tests.
- `results/figures/`: Generated plots (action distribution, learning curves, pareto front, etc.).

## Dataset & Credits
* The core notebook and dataset were originally authored by [Friend's Name / Kaggle Handle].
* The offline table uses BGE embeddings and FAISS indices.

## How to Run
1. Install the required packages:
   pip install -r requirements.txt
2. Open the notebook in `notebooks/adaptivek-rag-step2-rl-agents.ipynb`.
3. Run all cells top-to-bottom. (Note: The notebook expects the Kaggle Phase 0 dataset files to be attached/available).

## Results Summary
The `results/tables/main_results_lambda0.01.csv` shows that the **LinUCB (ours)** agent achieves a test reward of `0.6051`, outperforming the best fixed-k baseline (`0.5865`) and supervised regression (`0.5786`).
