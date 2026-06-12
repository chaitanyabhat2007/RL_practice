---
title: REINFORCE Agent — CartPole-v1
date: 2025-06-12
status: ✅ Complete
tags:
  - RL
  - policy-gradient
  - pytorch
  - CartPole
  - deep-learning
source: "https://github.com/chaitanyabhat2007/RL_practice/tree/main/REINFORCE_agent"
---
# REINFORCE Agent — CartPole-v1

## 🎯 What is this project?

This project is my first implementation of a **Policy Gradient** method in Reinforcement Learning — specifically the **REINFORCE algorithm** (Williams, 1992). The goal is to train an agent to balance a pole on a moving cart using nothing but trial, error, and calculus.

I built this from scratch using PyTorch and OpenAI's Gymnasium — no RL libraries, no shortcuts. The point was to deeply understand how an agent can *learn a policy* by directly optimizing the probability of taking good actions.

> **The core idea:** If an action led to high reward, make it more likely. If it led to low reward, make it less likely. Repeat until the agent is good.

This is fundamentally different from supervised learning — there is no "correct answer" to learn from. The agent discovers what works by interacting with the environment.


---

## 🔄 The Reinforcement Learning Loop

The agent and environment interact in a continuous cycle:

```mermaid
graph LR
    A[Agent] -->|action aₜ| B[Environment]
    B -->|state sₜ₊₁| A
    B -->|reward rₜ| A
```

At every timestep:
1. The agent observes the current **state** $s_t$
2. It selects an **action** $a_t$ based on its policy $\pi_\theta$
3. The environment returns a new **state** $s_{t+1}$ and a **reward** $r_t$
4. This repeats until the episode ends (pole falls)

### 🕹️ The CartPole-v1 Environment

The state $s_t$ is a vector of **4 numbers**:

| Variable | Description |
|---|---|
| $x$ | Cart position |
| $\dot{x}$ | Cart velocity |
| $\theta$ | Pole angle |
| $\dot{\theta}$ | Pole angular velocity |

The action space is **discrete** — just 2 choices:
- `0` → Push cart **left**
- `1` → Push cart **right**

The agent gets **+1 reward** for every timestep the pole stays upright. Max possible reward per episode = **500**.


---

## 📐 The Mathematics of REINFORCE

### The Objective

In supervised learning, we *minimize* a loss. In RL, we *maximize* the **expected total reward**:

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$$

Where:
- $\theta$ = the parameters of our neural network (the policy)
- $\tau$ = a trajectory (a full episode: $s_0, a_0, r_0, s_1, a_1, r_1, ...$)
- $R(\tau)$ = total reward collected in that trajectory

### The Policy Gradient Theorem

To maximize $J(\theta)$, we need its gradient. The key result is:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot G_t \right]$$

This is the **most important equation in this project.** Let's break it down:

| Term | What it means |
|---|---|
| $\pi_\theta(a_t \mid s_t)$ | Probability the network assigns to action $a_t$ in state $s_t$ |
| $\log \pi_\theta(a_t \mid s_t)$ | Log of that probability |
| $G_t$ | Total discounted reward from timestep $t$ onward |
| $\nabla_\theta \log \pi_\theta$ | Direction to nudge $\theta$ to make $a_t$ more/less likely |

### The Intuition

> If $G_t$ is **high** → the gradient pushes the network to make $a_t$ **more probable** in state $s_t$
> If $G_t$ is **low** → the gradient pushes the network to make $a_t$ **less probable** in state $s_t$

### Discounted Returns $G_t$

$$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots = \sum_{k=0}^{T-t} \gamma^k r_{t+k}$$

We use $\gamma = 0.99$ — rewards in the near future matter more than rewards far away.

### Why the Loss is Negative

PyTorch *minimizes* loss, but we want to *maximize* $J(\theta)$. So we flip the sign:

$$\mathcal{L} = -\sum_t \log \pi_\theta(a_t | s_t) \cdot G_t$$

### Return Whitening (Standardization)

Before computing the loss, we normalize $G_t$:

$$\hat{G}_t = \frac{G_t - \mu_G}{\sigma_G + \epsilon}$$

**Why?** Raw returns can vary wildly in scale across episodes (e.g., episode 1 returns ~10, episode 280 returns ~500). Without normalization, gradients become huge and unstable. Whitening keeps updates consistent.


---

## 🧠 The Policy Network

The policy $\pi_\theta$ is a simple 2-layer neural network that maps states to action probabilities.

### Architecture

```mermaid
graph LR
    A["Input<br/>state sₜ<br/>(4 values)"] --> B["Linear(4→128)"]
    B --> C["ReLU"]
    C --> D["Linear(128→2)"]
    D --> E["Categorical<br/>Distribution"]
    E --> F["Sample action aₜ"]
```

### Code

```python
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),  # 4 inputs → 128 hidden units
            nn.ReLU(),                     # non-linearity
            nn.Linear(hidden, action_dim)  # 128 → 2 raw logits (NOT probabilities)
        )

    def forward(self, x):
        return self.net(x)
```

### Key Design Decisions

> **Why output logits and not probabilities?**
> We let `torch.distributions.Categorical(logits=...)` handle the softmax internally. This is numerically more stable than applying softmax manually and then taking log.

> **Why 128 hidden units?**
> CartPole is a simple environment — 128 is more than enough capacity. Bigger networks would overfit or train slower with no benefit.

### From Logits to Action

```python
logits = policy(state_t)                        # raw scores for each action
dist = torch.distributions.Categorical(logits=logits)  # softmax → probabilities
action = dist.sample()                          # sample from distribution
log_prob = dist.log_prob(action)                # save log π(aₜ|sₜ) for the update
```

This is the **exploration mechanism** — the agent doesn't always pick the highest-scoring action. It samples, which means it explores.


---

## ⚙️ The Training Loop

The loop has exactly **3 phases** per episode:

```mermaid
graph TD
    A["Phase 1: Collect Trajectory<br/>Run episode, save log_probs + rewards"] --> B["Phase 2: Compute Returns<br/>Calculate Gₜ backwards with γ=0.99"]
    B --> C["Phase 3: Update Policy<br/>loss = -Σ log_prob × Gₜ → backprop"]
    C --> A
```

### Phase 1 — Collect Trajectory

```python
while not done:
    state_t = torch.FloatTensor(state)
    logits = policy(state_t)
    dist = torch.distributions.Categorical(logits=logits)
    action = dist.sample()

    log_probs.append(dist.log_prob(action))   # save log π(aₜ|sₜ)

    state, reward, terminated, truncated, _ = env.step(action.item())
    rewards.append(reward)                    # save rₜ
    done = terminated or truncated
```

> We run the full episode **before** doing any learning. REINFORCE is a **Monte Carlo** method — it needs the complete trajectory to compute $G_t$.

### Phase 2 — Compute Returns

```python
def compute_returns(rewards, gamma=0.99):
    returns = []
    G = 0.0
    for r in reversed(rewards):       # iterate backwards
        G = r + gamma * G             # Gₜ = rₜ + γ·Gₜ₊₁
        returns.insert(0, G)

    returns = torch.FloatTensor(returns)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)  # whiten
    return returns
```

> We iterate **backwards** because $G_t$ depends on all future rewards. Starting from the end is the efficient way to compute this.

### Phase 3 — Policy Update

```python
policy_loss = torch.stack(
    [-lp * Gt for lp, Gt in zip(log_probs, returns)]
).sum()

optimizer.zero_grad()    # clear old gradients — if you skip this, gradients accumulate!
policy_loss.backward()   # compute ∂L/∂θ for every parameter
optimizer.step()         # θ ← θ - lr × ∂L/∂θ
```

> **Why `zero_grad()` matters:** PyTorch accumulates gradients by default. Without zeroing, each update would include ghost gradients from previous episodes — training would break.

### Full Training Configuration

| Hyperparameter | Value | Why |
|---|---|---|
| Episodes | 500 | Enough for CartPole to converge |
| $\gamma$ | 0.99 | High discount — future rewards matter |
| Learning rate | 0.01 | Adam handles this well for policy gradients |
| Hidden units | 128 | Sufficient capacity for this environment |
| Optimizer | Adam | Adaptive LR, more stable than vanilla SGD |


---

## 📊 Training Results & Loss Curve Analysis

### Reward Progression

| Metric | Value |
|---|---|
| First 50 episodes avg | ~9.7 |
| Last 50 episodes avg | ~69.3 |
| Episodes hitting ≥ 475 | 36 out of 500 |
| Peak reward | 500 (perfect!) |

### Loss Curve

![[loss_curve.png]]

### What Actually Happened — Phase by Phase

**Phase 1 — Episodes 0 to ~150 (Reward ≈ 9–10)**
The agent is essentially random. Every action is nearly equally probable because the network weights are randomly initialized. The pole falls almost immediately every episode. The agent *is* learning, but the signal is too weak and noisy to show progress yet.

**Phase 2 — Episodes ~150 to ~280 (Reward spikes to 500)**
Something *clicks*. The agent starts associating certain states with certain actions and the rewards compound. By episode 280, it hits a perfect score of 500 consistently. This is the moment the policy gradient signal becomes strong enough to overcome the noise.

**Phase 3 — Episodes ~280 to 500 (Reward collapses and oscillates)**
This is the most important and honest part of the results. The reward crashes back down to ~10–100 and never fully stabilizes. **This is not a bug — this is a known fundamental weakness of REINFORCE.**

### Why Does It Collapse?

REINFORCE has **high variance** by design:

- Every episode, returns $G_t$ are computed from scratch — there is no memory
- A few unlucky episodes in a row can produce large negative gradients
- Those gradients can **overwrite** the good policy the agent just learned
- There is no mechanism to prevent catastrophic updates

> This is exactly why modern algorithms like **Actor-Critic** and **PPO** were invented — they add a *baseline* and *clipping* to stabilize training.

### Key Takeaway

> REINFORCE **can** solve CartPole — it hit 500 reward 36 times. But it **cannot reliably hold** that solution. The instability is not a failure of implementation — it is an honest reflection of the algorithm's limitations.


---

## ⚠️ Known Weaknesses of REINFORCE

Understanding *why* an algorithm fails is just as important as knowing why it works.

### 1. High Variance
Every update is based on a single episode's worth of experience. One bad episode can produce a massive, destructive gradient update. There is no averaging, no smoothing.

### 2. Sample Inefficiency
Each episode is collected, used **once** for a gradient update, and then **thrown away**. There is no experience replay. The agent cannot learn from past experience.

### 3. No Baseline
The raw return $G_t$ has no reference point. Even a "good" episode might have low absolute returns early in training, sending a weak or wrong signal.

### 4. No Stability Guarantee
There is nothing stopping a gradient update from completely destroying a good policy. One large step in the wrong direction and the agent forgets everything it learned.

---

## 🗺️ What Comes Next — The RL Roadmap

REINFORCE is the foundation. Every modern algorithm builds on top of it by fixing one or more of these weaknesses:

```mermaid
graph TD
    A["REINFORCE<br/>High variance, unstable"] -->|"Add value baseline"| B["Actor-Critic / A2C<br/>Reduces variance"]
    B -->|"Add clipping"| C["PPO<br/>Stable, sample efficient"]
    C -->|"Add human feedback"| D["RLHF<br/>How ChatGPT is trained"]
```

| Algorithm | What it fixes |
|---|---|
| **Actor-Critic** | Adds a *critic* network that estimates $V(s)$ as a baseline — reduces variance |
| **A3C** | Runs multiple agents in parallel — fixes sample inefficiency |
| **PPO** | Clips gradient updates so the policy can't change too drastically — fixes instability |
| **RLHF** | Replaces the reward function with human preferences — powers modern LLMs |

> Every time you use ChatGPT, you are interacting with a system trained using a descendant of this exact algorithm.


---

## 💡 Key Insights & Personal Reflections

### The Log Derivative Trick
The most elegant piece of math in this entire project. We can't directly differentiate through a *sampling* operation. But by rewriting the gradient as:

$$\nabla_\theta \mathbb{E}[R] = \mathbb{E}\left[R \cdot \nabla_\theta \log \pi_\theta(a|s)\right]$$

...we turn an intractable problem into something we can estimate with samples. This trick appears everywhere in modern ML — variational autoencoders, diffusion models, RLHF.

### Probability Distributions as Policies
Before this project, "policy" was an abstract word. Now it's concrete — at every timestep, the network outputs a probability distribution over actions. The agent doesn't just *pick* an action, it *samples* from a distribution. That sampling is what gives it exploration for free.

### The Difference Between DL and RL
In deep learning, the loss function is fixed and the labels tell you exactly what's wrong. In RL, there are no labels. The only signal is a scalar reward that arrives *after* a sequence of decisions. Figuring out which decision caused that reward — the **credit assignment problem** — is the central challenge of RL.

### Honest Assessment of My Results
The agent hit a perfect score of 500 on 36 out of 500 episodes. But it never *stayed* there. If I were to improve this, the next step would be adding a **baseline** — subtracting the average return from $G_t$ before computing the loss. That single change would significantly reduce variance and stabilize training.

---

## 📎 References & Resources

- Williams, R.J. (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning.* Machine Learning, 8, 229–256.
- [OpenAI Gymnasium — CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [PyTorch Distributions](https://pytorch.org/docs/stable/distributions.html)
- [Spinning Up in Deep RL — OpenAI](https://spinningup.openai.com/en/latest/)

---

*Built and documented by Chaitanya N Bhat — June 2026*