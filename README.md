# Awesome Language World Models for LLM-Based Agents

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![IEEE TSMC](https://img.shields.io/badge/IEEE_TSMC-2026-00629B)](https://ieeexplore.ieee.org/document/11834708)
[![arXiv](https://img.shields.io/badge/arXiv-2606.09032-B31B1B)](https://arxiv.org/abs/2606.09032)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sustech-nlp/awesome-text-world-models/pulls)

What will an agent observe if it clicks a button, runs a command, or calls a tool? **Language world models (LWMs)** use natural or formal language to predict the consequences of actions. They can also work with multimodal observations such as screenshots.

This collection accompanies [**Bridging the Agent-World Gap: A Survey of Language World Models for LLM-Based Agents**](https://doi.org/10.1109/TSMC.2026.3756266), published in *IEEE Transactions on Systems, Man, and Cybernetics: Systems*.

**94 papers** · Updated December 2026 · [Browse by topic](#browse-by-topic) · [Citation](#citation) · [Contribute](#contributing)

![Timeline of language world models for agents](assets/timeline.png)

## News

* **December 2026** · The survey is available on [IEEE Xplore](https://ieeexplore.ieee.org/document/11834708). We updated the figures, paper titles, and publication links.
* **June 2026** · We released the [first preprint](https://arxiv.org/abs/2606.09032v1).

## Browse by topic

The section numbers follow the survey. A paper can appear under more than one topic. For example, *From Word to World* studies how to train a simulator, use it to generate experience, check proposed actions, and evaluate its predictions.

![How construction, training, inference, and evaluation fit together](assets/lifecycle.png)

| Research question | Topics |
| --- | --- |
| How can an agent learn environment dynamics? | [Learning](#31-learning-based-construction) · [Prompting](#32-prompt-based-construction) · [Executable models](#33-programmatic-construction) |
| How can simulations help train an agent? | [Internalization](#41-internalizing-world-models-into-agent-parameters) · [Training environments](#42-world-models-as-training-environments) · [User simulation](#43-user-simulation-for-agent-training) |
| How can an agent use predictions before acting? | [Shallow lookahead](#51-shallow-lookahead) · [Tree search](#52-deep-tree-search) · [Verification](#53-world-models-as-verifiers) |
| How reliable is a simulator? | [Model quality](#61-evaluating-world-models) · [Evaluation environments](#62-world-models-as-evaluation-environments) · [Simulator validity](#63-simulator-validity) |

## 3. Building Language World Models

![Learning, prompting, and programmatic construction](assets/build-pipeline-v2.png)

### 3.1 Learning-Based Construction

Learn a transition model from trajectories or feedback on predicted outcomes.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Agent Learning via Early Experience](https://arxiv.org/abs/2510.08558) | 2026 | ICML 2026 |  |
| [Beyond State Consistency: Behavior Consistency in Text-Based World Models](https://arxiv.org/abs/2604.13824) | 2026 | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.233/) | [Code](https://github.com/Ricardo-H/behr-wm) |
| [Computer-Using World Model](https://arxiv.org/abs/2602.17365) | 2026 | arXiv |  |
| [DynaWeb: Model-Based Reinforcement Learning of Web Agents](https://arxiv.org/abs/2601.22149) | 2026 | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2404/) |  |
| [From Word to World: Can Large Language Models be Implicit Text-based World Models?](https://arxiv.org/abs/2512.18832) | 2026 | [ACL 2026](https://aclanthology.org/2026.acl-long.366/) | [Code](https://github.com/X1AOX1A/Word2World) |
| [Reinforcement World Model Learning for LLM-based Agents](https://arxiv.org/abs/2602.05842) | 2026 | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152104) |  |
| [Self-Improving World Modelling with Latent Actions (SWIRL)](https://arxiv.org/abs/2602.06130) | 2026 | arXiv | [Code](https://github.com/yfqiu-nlp/swirl) |
| [WebWorld: A Large-Scale World Model for Web Agent Training](https://arxiv.org/abs/2602.14721) | 2026 | ICML 2026 |  |
| [Why Do LLM Agents Fail in Exploring New Environments? A World-Modeling Perspective (SPA)](https://arxiv.org/abs/2510.15047) | 2026 | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1023/) | [Code](https://github.com/shiqichen17/SPA) |
| [CWM: An Open-Weights LLM for Research on Code Generation with World Models](https://arxiv.org/abs/2510.02387) | 2025 | arXiv | [Code](https://github.com/facebookresearch/cwm) |
| [Making Large Language Models into World Models with Precondition and Effect Knowledge](https://aclanthology.org/2025.coling-main.503/) | 2025 | COLING 2025 |  |
| [RLVR-World: Training World Models with Reinforcement Learning](https://arxiv.org/abs/2505.13934) | 2025 | NeurIPS 2025 | [Code](https://github.com/thuml/RLVR-World) |

### 3.2 Prompt-Based Construction

Use instructions, demonstrations, or retrieved experience to predict what happens next.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Agentic Episodic Control](https://aclanthology.org/2026.findings-acl.654/) | 2026 | Findings of ACL 2026 | [Code](https://github.com/Xidong-Yang/Agentic_Episodic_Control) |
| [Aligning Agentic World Models via Knowledgeable Experience Learning (WorldMind)](https://arxiv.org/abs/2601.13247) | 2026 | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.668/) | [Code](https://github.com/zjunlp/WorldMind) |
| [MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Minecraft Agents](https://arxiv.org/abs/2603.13131) | 2026 | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155208) | [Code](https://github.com/xzw-ustc/MC-MineEvolve) |
| [R-WoM: Retrieval-augmented World Model For Computer-use Agents](https://arxiv.org/abs/2510.11892) | 2026 | ICLR 2026 |  |
| [Test-Time Adaptation for LLM Agents via Environment Interaction](https://arxiv.org/abs/2511.04847) | 2026 | ICLR 2026 | [Code](https://github.com/r2llab/GTTA) |
| [Evo-Memory: Benchmarking LLM Agent Test-time Learning with Self-Evolving Memory](https://arxiv.org/abs/2511.20857) | 2025 | arXiv |  |
| [Is Your LLM Secretly a World Model of the Internet? Model-Based Planning for Web Agents (WebDreamer)](https://arxiv.org/abs/2411.06559) | 2025 | TMLR | [Code](https://github.com/osu-nlp-group/webdreamer) |
| [MINDSTORES: Memory-Informed Neural Decision Synthesis for Task-Oriented Reinforcement in Embodied Systems](https://arxiv.org/abs/2501.19318) | 2025 | ICLR 2025 |  |
| [World Model Implanting for Test-Time Adaptation of Embodied Agents](https://proceedings.mlr.press/v267/yoo25a.html) | 2025 | ICML 2025 | [Code](https://github.com/mjyoo2/WorMI) |
| [TRAD: Enhancing LLM Agents with Step-Wise Thought Retrieval and Aligned Decision](https://arxiv.org/abs/2403.06221) | 2024 | SIGIR 2024 | [Code](https://github.com/skyriver-2000/TRAD-Official) |
| [Knowledge-enhanced Agents for Interactive Text Games](https://arxiv.org/abs/2305.05091) | 2023 | K-CAP 2023 |  |
| [Large Language Models as Commonsense Knowledge for Large-Scale Task Planning (LLM-MCTS)](https://arxiv.org/abs/2305.14078) | 2023 | NeurIPS 2023 | [Code](https://github.com/1989Ryan/llm-mcts) |

### 3.3 Programmatic Construction

Represent environment dynamics as executable programs, rules, or symbolic state transitions.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Agent World Model: Infinity Synthetic Environments for Agentic Reinforcement Learning](https://arxiv.org/abs/2602.10090) | 2026 | ICML 2026 | [Code](https://github.com/Snowflake-Labs/agent-world-model) |
| [Agent2World: Learning to Generate Symbolic World Models via Adaptive Multi-Agent Feedback](https://arxiv.org/abs/2512.22336) | 2026 | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155447) | [Code](https://github.com/DeepExperience/agent2world) |
| [AutoWebWorld: Synthesizing Infinite Verifiable Web Environments via Finite State Machines](https://arxiv.org/abs/2602.14296) | 2026 | [ICML 2026](https://proceedings.mlr.press/v306/wu26ar.html) | [Code](https://github.com/Evanwu1125/AutoWebWorld) |
| [CLI-Gym: Scalable CLI Task Generation via Agentic Environment Inversion](https://arxiv.org/abs/2602.10999) | 2026 | arXiv | [Code](https://github.com/LiberCoders/CLI-Gym) |
| [Code World Models for General Game Playing](https://arxiv.org/abs/2510.04542) | 2026 | ICLR 2026 |  |
| [Code2World: A GUI World Model via Renderable Code Generation](https://arxiv.org/abs/2602.09856) | 2026 | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151489) | [Code](https://github.com/AMAP-ML/Code2World) |
| [daVinci-Env: Open SWE Environment Synthesis at Scale](https://arxiv.org/abs/2603.13023) | 2026 | arXiv | [Code](https://github.com/GAIR-NLP/OpenSWE) |
| [EnvScaler: Scaling Tool-Interactive Environments for LLM Agent via Programmatic Synthesis](https://arxiv.org/abs/2601.05808) | 2026 | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.407/) | [Code](https://github.com/RUC-NLPIR/EnvScaler) |
| [Game-RL: Synthesizing Multimodal Verifiable Game Data to Boost VLMs' General Reasoning](https://arxiv.org/abs/2505.13886) | 2026 | ICLR 2026 | [Code](https://github.com/tongjingqi/Game-RL) |
| [One Life to Learn: Inferring Symbolic World Models for Stochastic Environments from Unguided Exploration](https://proceedings.iclr.cc/paper_files/paper/2026/file/a24d08f2eecc6c96f4a0ad37a74ddeca-Paper-Conference.pdf) | 2026 | ICLR 2026 |  |
| [PatchWorld: Gradient-Free Optimization of Executable World Models for Agent Environments](https://arxiv.org/abs/2605.30880) | 2026 | arXiv | [Code](https://github.com/HKBU-KnowComp/PatchWorld) |
| [RLVE: Scaling Up Reinforcement Learning for Language Models with Adaptive Verifiable Environments](https://arxiv.org/abs/2511.07317) | 2026 | ICML 2026 | [Code](https://github.com/Zhiyuan-Zeng/RLVE) |
| [ScaleEnv: Scaling Environment Synthesis from Scratch for Generalist Interactive Tool-Use Agent Training](https://arxiv.org/abs/2602.06820) | 2026 | ICML 2026 |  |
| [SWE-World: Building Software Engineering Agents in Docker-Free Environments](https://arxiv.org/abs/2602.03419) | 2026 | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1937/) | [Code](https://github.com/RUCAIBox/SWE-World) |
| [Towards General Agentic Intelligence via Environment Scaling (AgentScaler)](https://arxiv.org/abs/2509.13311) | 2026 | Findings of ACL 2026 |  |
| [Web World Models](https://arxiv.org/abs/2512.23676) | 2025 | arXiv | [Code](https://github.com/Princeton-AI2-Lab/Web-World-Models) |

## 4. Training-Time World Models

![Internalizing dynamics, training in simulated environments, and simulating users](assets/training-loops-v3.png)

### 4.1 Internalizing World Models into Agent Parameters

Train an agent to predict outcomes as part of its own reasoning.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Agent Learning via Early Experience](https://arxiv.org/abs/2510.08558) | 2026 | ICML 2026 |  |
| [Dyna-Mind: Learning to Simulate from Experience for Better AI Agents](https://arxiv.org/abs/2510.09577) | 2026 | ICLR 2026 |  |
| [Dyna-Think: Synergizing Reasoning, Acting, and World Model Simulation in AI Agents](https://arxiv.org/abs/2506.00320) | 2026 | [ICLR 2026 Workshop on World Models](https://openreview.net/forum?id=aTizqTM3xE) |  |
| [Reinforcement World Model Learning for LLM-based Agents](https://arxiv.org/abs/2602.05842) | 2026 | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152104) |  |
| [Why Do LLM Agents Fail in Exploring New Environments? A World-Modeling Perspective (SPA)](https://arxiv.org/abs/2510.15047) | 2026 | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1023/) | [Code](https://github.com/shiqichen17/SPA) |

### 4.2 World Models as Training Environments

Generate experience or policy feedback by interacting with a simulated environment.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [DeepAgent: A General Reasoning Agent with Scalable Toolsets](https://arxiv.org/abs/2510.21618) | 2026 | WWW 2026 | [Code](https://github.com/RUC-NLPIR/DeepAgent) |
| [DynaWeb: Model-Based Reinforcement Learning of Web Agents](https://arxiv.org/abs/2601.22149) | 2026 | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2404/) |  |
| [From Word to World: Can Large Language Models be Implicit Text-based World Models?](https://arxiv.org/abs/2512.18832) | 2026 | [ACL 2026](https://aclanthology.org/2026.acl-long.366/) | [Code](https://github.com/X1AOX1A/Word2World) |
| [Scaling Agent Learning via Experience Synthesis (DreamGym)](https://arxiv.org/abs/2511.03773) | 2026 | ICLR 2026 |  |
| [Towards General Agentic Intelligence via Environment Scaling (AgentScaler)](https://arxiv.org/abs/2509.13311) | 2026 | Findings of ACL 2026 |  |
| [WebSynthesis: World Model-Guided Monte Carlo Tree Search for Efficient WebAgent Trajectory Synthesis](https://arxiv.org/abs/2507.04370) | 2026 | ACL 2026 |  |
| [Simulating Environments with Reasoning Models for Agent Training (Simia)](https://arxiv.org/abs/2511.01824) | 2025 | arXiv |  |
| [SPICE: Self-Play In Corpus Environments Improves Reasoning](https://arxiv.org/abs/2510.24684) | 2025 | arXiv |  |
| [WebEvolver: Enhancing Web Agent Self-Improvement with Co-evolving World Model](https://arxiv.org/abs/2504.21024) | 2025 | EMNLP 2025 | [Code](https://github.com/Tencent/SelfEvolvingAgent) |

### 4.3 User Simulation for Agent Training

Train conversational agents with simulated users who have goals, preferences, and private information.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Cold-Start Personalization via Training-Free Priors from Structured World Models (Pep)](https://arxiv.org/abs/2602.15012) | 2026 | ICLR 2026 Workshop |  |
| [Flipping the Dialogue: Training and Evaluating User Language Models (UserLM)](https://arxiv.org/abs/2510.06552) | 2026 | ICLR 2026 |  |
| [HER: Human-like Reasoning and Reinforcement Learning for LLM Role-playing](https://arxiv.org/abs/2601.21459) | 2026 | Findings of ACL 2026 | [Code](https://github.com/cydu24/HER) |
| [HumanLM: Simulating Users with State Alignment Beats Response Imitation](https://arxiv.org/abs/2603.03303) | 2026 | [ICML 2026](https://proceedings.mlr.press/v306/wu26k.html) |  |
| [Learning Personalized Agents from Human Feedback (PAHF)](https://arxiv.org/abs/2602.16173) | 2026 | arXiv |  |
| [OpenClaw-RL: Train Any Agent Simply by Talking](https://arxiv.org/abs/2603.10165) | 2026 | arXiv | [Code](https://github.com/Gen-Verse/OpenClaw-RL) |
| [Training Proactive and Personalized LLM Agents](https://arxiv.org/abs/2511.02208) | 2026 | [COLM 2026](https://openreview.net/forum?id=jzp29vOA6c) | [Code](https://github.com/thunlp/ProactiveAgent) |
| [Echo-N1: Affective RL Frontier](https://arxiv.org/abs/2512.00344) | 2025 | arXiv |  |
| [UserRL: Training Interactive User-Centric Agent via Reinforcement Learning](https://arxiv.org/abs/2509.19736) | 2025 | arXiv | [Code](https://github.com/SalesforceAIResearch/UserRL) |

## 5. Inference-Time World Models

![Lookahead, tree search, and verification](assets/inference-pipeline-v3.png)

### 5.1 Shallow Lookahead

Simulate a small number of steps to compare candidate actions.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Dyna-Think: Synergizing Reasoning, Acting, and World Model Simulation in AI Agents](https://arxiv.org/abs/2506.00320) | 2026 | [ICLR 2026 Workshop on World Models](https://openreview.net/forum?id=aTizqTM3xE) |  |
| [Model-Based Imaginative Planning for Embodied Agents (IMPLEMENT)](https://aclanthology.org/2026.acl-long.827/) | 2026 | ACL 2026 |  |
| [When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning (AVIC)](https://arxiv.org/abs/2602.08236) | 2026 | [NeurIPS 2026](https://neurips.cc/virtual/2026/loc/atlanta/poster/155803) |  |
| [Is Your LLM Secretly a World Model of the Internet? Model-Based Planning for Web Agents (WebDreamer)](https://arxiv.org/abs/2411.06559) | 2025 | TMLR | [Code](https://github.com/osu-nlp-group/webdreamer) |
| [SimuRA: A World-Model-Driven Simulative Reasoning Architecture for General Goal-Oriented Agents](https://arxiv.org/abs/2507.23773) | 2025 | arXiv |  |
| [WALL-E: World Alignment by NeuroSymbolic Learning improves World Model-based LLM Agents](https://arxiv.org/abs/2504.15785) | 2025 | NeurIPS 2025 | [Code](https://github.com/elated-sawyer/WALL-E) |
| [Web Agents with World Models: Learning and Leveraging Environment Dynamics in Web Navigation (WMA)](https://arxiv.org/abs/2410.13232) | 2025 | ICLR 2025 |  |

### 5.2 Deep Tree Search

Explore alternative action sequences and use predicted outcomes to guide search.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Code World Models for General Game Playing](https://arxiv.org/abs/2510.04542) | 2026 | ICLR 2026 |  |
| [Fact-Augmented Lookahead Planning for LLM Agents (LWM-Planner)](https://arxiv.org/abs/2506.09171) | 2026 | [AISTATS 2026](https://proceedings.mlr.press/v300/holt26a.html) |  |
| [Synthesizing World Models for Bilevel Planning (TheoryCoder)](https://arxiv.org/abs/2503.20124) | 2025 | TMLR |  |
| [Agent Q: Advanced Reasoning and Learning for Autonomous AI Agents](https://arxiv.org/abs/2408.07199) | 2024 | arXiv |  |
| [Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models (LATS)](https://arxiv.org/abs/2310.04406) | 2024 | ICML 2024 | [Code](https://github.com/lapisrocks/LanguageAgentTreeSearch) |
| [Large Language Models as Commonsense Knowledge for Large-Scale Task Planning (LLM-MCTS)](https://arxiv.org/abs/2305.14078) | 2023 | NeurIPS 2023 | [Code](https://github.com/1989Ryan/llm-mcts) |
| [Reasoning with Language Model is Planning with World Model (RAP)](https://aclanthology.org/2023.emnlp-main.507/) | 2023 | EMNLP 2023 | [Code](https://github.com/maitrix-org/llm-reasoners) |

### 5.3 World Models as Verifiers

Check a proposed action and revise it before execution.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Budget-Constrained Agentic Large Language Models: Intention-Based Planning for Costly Tool Use (INTENT)](https://arxiv.org/abs/2602.11541) | 2026 | arXiv |  |
| [Can We Predict Before Executing Machine Learning Agents? (FOREAGENT)](https://arxiv.org/abs/2601.05930) | 2026 | ACL 2026 | [Code](https://github.com/zjunlp/predict-before-execute) |
| [Computer-Using World Model](https://arxiv.org/abs/2602.17365) | 2026 | arXiv |  |
| [From Word to World: Can Large Language Models be Implicit Text-based World Models?](https://arxiv.org/abs/2512.18832) | 2026 | [ACL 2026](https://aclanthology.org/2026.acl-long.366/) | [Code](https://github.com/X1AOX1A/Word2World) |
| [Gecko: A Simulation Environment with Stateful Feedback for Refining Agent Tool Calls](https://proceedings.mlr.press/v306/zhang26cv.html) | 2026 | ICML 2026 | [Code](https://github.com/camel-ai/gecko) |
| [SWE-World: Building Software Engineering Agents in Docker-Free Environments](https://arxiv.org/abs/2602.03419) | 2026 | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1937/) | [Code](https://github.com/RUCAIBox/SWE-World) |
| [World-Model-Augmented Web Agents with Action Correction (WAC)](https://arxiv.org/abs/2602.15384) | 2026 | arXiv |  |

## 6. Evaluation

![Prediction accuracy, downstream utility, and simulated evaluation environments](assets/evaluation-pipeline-v2.png)

### 6.1 Evaluating World Models

Measure prediction fidelity, behavioral consistency, and the effect of simulation errors on agent performance.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [Beyond State Consistency: Behavior Consistency in Text-Based World Models](https://arxiv.org/abs/2604.13824) | 2026 | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.233/) | [Code](https://github.com/Ricardo-H/behr-wm) |
| [Current Agents Fail to Leverage World Model as Tool for Foresight](https://aclanthology.org/2026.acl-long.623/) | 2026 | ACL 2026 |  |
| [ENACT: Evaluating Embodied Cognition with World Modeling of Egocentric Interaction](https://arxiv.org/abs/2511.20937) | 2026 | ICLR 2026 | [Code](https://github.com/mll-lab-nu/ENACT) |
| [From Word to World: Can Large Language Models be Implicit Text-based World Models?](https://arxiv.org/abs/2512.18832) | 2026 | [ACL 2026](https://aclanthology.org/2026.acl-long.366/) | [Code](https://github.com/X1AOX1A/Word2World) |
| [LLM-Based World Models Can Make Decisions Solely, But Rigorous Evaluations are Needed](https://arxiv.org/abs/2411.08794) | 2026 | TMLR | [Code](https://github.com/joannacyang/WorldModel_TMLR) |
| [What Do LLM Agents Know About Their World? Task2Quiz: A Paradigm for Studying Environment Understanding](https://arxiv.org/abs/2601.09503) | 2026 | arXiv | [Code](https://github.com/ALEX-nlp/Task2Quiz) |
| [Text2World: Benchmarking Large Language Models for Symbolic World Model Generation](https://arxiv.org/abs/2502.13092) | 2025 | Findings of ACL 2025 | [Code](https://github.com/Aaron617/text2world) |
| [The Safety Challenge of World Models for Embodied AI Agents: A Review](https://arxiv.org/abs/2510.05865) | 2025 | arXiv |  |
| [WorldPrediction: A Benchmark for High-level World Modeling and Long-horizon Procedural Planning](https://arxiv.org/abs/2506.04363) | 2025 | ICML 2025 Workshop | [Code](https://github.com/facebookresearch/WorldPrediction) |
| [Can Language Models Serve as Text-Based World Simulators? (ByteSized32)](https://arxiv.org/abs/2406.06485) | 2024 | ACL 2024 | [Code](https://github.com/cognitiveailab/GPT-simulator) |

### 6.2 World Models as Evaluation Environments

Use a simulator as a test environment for agents.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [LifeSim: Long-Horizon User Life Simulator for Personalized Assistant Evaluation](https://arxiv.org/abs/2603.12152) | 2026 | Findings of ACL 2026 | [Code](https://github.com/dfy37/lifesim) |
| [MobileWorldBench: Towards Semantic World Modeling For Mobile Agents](https://arxiv.org/abs/2512.14014) | 2026 | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2401/) | [Code](https://github.com/jacklishufan/MobileWorld) |
| [RECODE-H: A Benchmark for Research Code Development with Interactive Human Feedback](https://arxiv.org/abs/2510.06186) | 2026 | ICLR 2026 | [Code](https://github.com/ChunyuMiao98/RECODE) |
| [World of Workflows: A Benchmark for Bringing World Models to Enterprise Systems](https://arxiv.org/abs/2601.22130) | 2026 | arXiv | [Code](https://github.com/Skyfall-Research/world-of-workflows) |
| [τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment](https://arxiv.org/abs/2506.07982) | 2026 | [ICML 2026](https://proceedings.mlr.press/v306/barres26a.html) | [Code](https://github.com/sierra-research/tau2-bench) |
| [AutoEnv: Automated Environments for Measuring Cross-Environment Agent Learning](https://arxiv.org/abs/2511.19304) | 2025 | arXiv | [Code](https://github.com/FoundationAgents/AutoEnv) |
| [Faithful Simulation of User-Agent-Environment Interactions for Scalable LLM Agent Evaluation (FUSE)](https://openreview.net/forum?id=Dg1IcqsRgt) | 2025 | Workshop on Scaling Environments for Agents | [Code](https://github.com/akudrinsky/faithful_simulation) |
| [LLMs as World Models: Data-Driven and Human-Centered Pre-Event Simulation for Disaster Impact Assessment](https://aclanthology.org/2025.emnlp-main.153/) | 2025 | EMNLP 2025 |  |
| [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045) | 2025 | ICLR 2025 | [Code](https://github.com/sierra-research/tau-bench) |

### 6.3 Simulator Validity

Check whether conclusions from simulated evaluations hold for real users and environments.

| Paper | Year | Venue | Code |
| --- | --- | --- | --- |
| [IDRBench: Benchmarking the Interactive Capabilities of Deep Research Agents](https://arxiv.org/abs/2601.06676) | 2026 | arXiv |  |
| [Interactive Benchmarks](https://arxiv.org/abs/2603.04737) | 2026 | arXiv | [Code](https://github.com/interactivebench/interactivebench) |
| [Lost in Simulation: LLM-Simulated Users are Unreliable Proxies for Human Users in Agentic Evaluations](https://arxiv.org/abs/2601.17087) | 2026 | [ACL 2026](https://aclanthology.org/2026.acl-long.2192/) |  |
| [Mind the Sim2Real Gap in User Simulation for Agentic Tasks](https://arxiv.org/abs/2603.11245) | 2026 | COLM 2026 |  |
| [Large Emotional World Model](https://arxiv.org/abs/2512.24149) | 2025 | arXiv |  |
| [SimulatorArena: Are User Simulators Reliable Proxies for Multi-Turn Evaluation of AI Assistants?](https://aclanthology.org/2025.emnlp-main.1786/) | 2025 | EMNLP 2025 | [Code](https://github.com/microsoft/SimulatorArena) |

## Citation

```bibtex
@article{li2026textworldmodels,
  author  = {Li, Yixia and Wang, Hongru and Lai, Peng and Ruan, Zhiwen and
             Zhu, He and Zhu, Youxin and Zhao, Ganlong and Hu, Minda and
             Chen, Yun and Yang, Sibei and Li, Peng and Pan, Jeff Z. and
             Pan, Jia and Chen, Guanhua and Liu, Yang and Li, Guanbin},
  title   = {Bridging the Agent-World Gap: A Survey of Language World Models for {LLM}-Based Agents},
  journal = {IEEE Transactions on Systems, Man, and Cybernetics: Systems},
  year    = {2026},
  note    = {Early access},
  doi     = {10.1109/TSMC.2026.3756266},
  url     = {https://ieeexplore.ieee.org/document/11834708}
}
```

## Contributing

[Open an issue](https://github.com/sustech-nlp/awesome-text-world-models/issues/new) or [submit a pull request](https://github.com/sustech-nlp/awesome-text-world-models/compare) with a paper link and a short explanation of what the model predicts given an action. Include the publication venue and code repository when available.

Link the title to the paper and the venue to the proceedings. Keep the same title across sections. Use the publication year for published papers and the preprint year otherwise.

Contact [liyixia@me.com](mailto:liyixia@me.com).
