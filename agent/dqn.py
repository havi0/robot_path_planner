"""Deep Q-Network: experience replay, target network, epsilon-greedy, optional Double DQN.

Optional extensions (all off by default, so older checkpoints load and behave exactly as before):
  * dueling heads        dqn.dueling            Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)   (Wang et al. 2016)
  * prioritized replay   dqn.prioritized_replay sample transitions in proportion to |TD error|^alpha,
                                                correct the bias with importance weights (Schaul et al. 2016)
  * n-step returns       handled by the trainer; every stored transition carries its own discount
                         gamma^k, so targets are  R + gamma^k * (1 - terminal) * Q_target(s_{t+k}, a*).
"""
import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=(128, 128), dueling=False):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.dueling = bool(dueling)
        if self.dueling:
            self.trunk = nn.Sequential(*layers)
            self.value = nn.Linear(d, 1)
            self.adv = nn.Linear(d, n_actions)
        else:   # same module layout as before, so existing state_dicts load unchanged
            layers.append(nn.Linear(d, n_actions))
            self.net = nn.Sequential(*layers)

    def forward(self, x):
        if not self.dueling:
            return self.net(x)
        z = self.trunk(x)
        a = self.adv(z)
        return self.value(z) + a - a.mean(dim=-1, keepdim=True)


class ReplayBuffer:
    """Fixed-size ring buffer stored in pre-allocated numpy arrays. Each transition stores its own
    discount (gamma^k for a k-step return); a 1-step buffer simply stores gamma everywhere."""

    def __init__(self, capacity, obs_dim, rng, gamma=0.99):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.full(capacity, gamma, dtype=np.float32)
        self.gamma = gamma
        self.pos = 0
        self.size = 0
        self.rng = rng

    def add(self, obs, action, reward, next_obs, terminated, discount=None):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i] = next_obs, float(terminated)
        self.discounts[i] = self.gamma if discount is None else discount
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def _batch(self, idx):
        return (torch.from_numpy(self.obs[idx]), torch.from_numpy(self.actions[idx]),
                torch.from_numpy(self.rewards[idx]), torch.from_numpy(self.next_obs[idx]),
                torch.from_numpy(self.dones[idx]), torch.from_numpy(self.discounts[idx]))

    def sample(self, batch_size):
        """(obs, action, reward, next_obs, done) - the original 5-tuple API."""
        return self.sample_full(batch_size)[:5]

    def sample_full(self, batch_size):
        """(obs, action, reward, next_obs, done, discount)."""
        idx = self.rng.integers(0, self.size, size=batch_size)
        return self._batch(idx)

    def __len__(self):
        return self.size


class SumTree:
    """Binary sum tree over `capacity` leaves (rounded up to a power of two) for O(log n)
    proportional sampling. All batch operations are vectorised over tree levels."""

    def __init__(self, capacity):
        n = 1
        while n < capacity:
            n *= 2
        self.n = n
        self.tree = np.zeros(2 * n, dtype=np.float64)

    def total(self):
        return float(self.tree[1])

    def set(self, idx, values):
        nodes = np.asarray(idx, dtype=np.int64) + self.n
        self.tree[nodes] = values
        nodes = np.unique(nodes // 2)
        while nodes.size and nodes[0] >= 1:
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]
            if nodes[0] == 1:
                break
            nodes = np.unique(nodes // 2)

    def find(self, values):
        """Leaf index whose cumulative-sum interval contains each value."""
        node = np.ones(len(values), dtype=np.int64)
        v = np.asarray(values, dtype=np.float64).copy()
        while node[0] < self.n:
            left = 2 * node
            lv = self.tree[left]
            go_right = v > lv
            v = np.where(go_right, v - lv, v)
            node = np.where(go_right, left + 1, left)
        return node - self.n


class PrioritizedReplayBuffer(ReplayBuffer):
    """Proportional prioritized replay (Schaul et al. 2016). New transitions get the current
    maximum priority so every transition is replayed at least once."""

    def __init__(self, capacity, obs_dim, rng, gamma=0.99, alpha=0.6, eps=1e-3):
        super().__init__(capacity, obs_dim, rng, gamma)
        self.alpha, self.eps = alpha, eps
        self.tree = SumTree(capacity)
        self.max_priority = 1.0

    def add(self, *args, **kwargs):
        i = super().add(*args, **kwargs)
        self.tree.set([i], [self.max_priority ** self.alpha])
        return i

    def sample(self, batch_size, beta=0.4):
        return self.sample_full(batch_size, beta)[:5]

    def sample_full(self, batch_size, beta=0.4):
        """(obs, action, reward, next_obs, done, discount, importance_weights, indices)."""
        total = self.tree.total()
        seg = total / batch_size
        u = (np.arange(batch_size) + self.rng.random(batch_size)) * seg      # stratified
        idx = np.clip(self.tree.find(np.minimum(u, total * (1 - 1e-12))), 0, self.size - 1)
        p = self.tree.tree[idx + self.tree.n] / total
        w = (self.size * np.maximum(p, 1e-12)) ** (-beta)
        w = (w / w.max()).astype(np.float32)
        return (*self._batch(idx), torch.from_numpy(w), idx)

    def update_priorities(self, idx, td_errors):
        pr = np.abs(np.asarray(td_errors, dtype=np.float64)) + self.eps
        self.max_priority = max(self.max_priority, float(pr.max()))
        self.tree.set(idx, pr ** self.alpha)


class DQNAgent:
    def __init__(self, obs_dim, n_actions, dcfg, seed=0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.cfg = dcfg
        self.obs_dim, self.n_actions = obs_dim, n_actions
        dueling = bool(dcfg.get("dueling", False))
        self.q = QNetwork(obs_dim, n_actions, dcfg.hidden, dueling)
        self.q_target = QNetwork(obs_dim, n_actions, dcfg.hidden, dueling)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=dcfg.lr)
        self.prioritized = bool(dcfg.get("prioritized_replay", False))
        if self.prioritized:
            self.buffer = PrioritizedReplayBuffer(dcfg.buffer_size, obs_dim, self.rng, dcfg.gamma,
                                                  alpha=dcfg.get("per_alpha", 0.6))
        else:
            self.buffer = ReplayBuffer(dcfg.buffer_size, obs_dim, self.rng, dcfg.gamma)
        self.updates = 0
        self.memory_factory = None     # set by the trainer / loader when the policy uses observation memory

    def epsilon(self, step):
        c = self.cfg
        frac = min(1.0, step / c.eps_decay_steps)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def beta(self):
        """Importance-sampling exponent, annealed linearly to 1 over dqn.per_beta_updates updates."""
        b0 = self.cfg.get("per_beta_start", 0.4)
        return min(1.0, b0 + (1.0 - b0) * self.updates / max(1, self.cfg.get("per_beta_updates", 200000)))

    def act(self, obs, epsilon=0.0):
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            return int(self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(1).item())

    def q_values(self, obs):
        with torch.no_grad():
            return self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    def td_targets(self, rew, nxt, done, discount=None):
        """Bellman targets: r + discount * (1 - terminal) * Q_target(s', a*), where a* is chosen by the
        online network (Double DQN) or the target network (plain DQN). `done` is 1 only for TRUE
        terminal states (goal / collision); time-limit truncations are stored with done = 0 so
        they still bootstrap. `discount` is gamma^k per sample (k-step returns); default gamma."""
        c = self.cfg
        disc = c.gamma if discount is None else discount
        with torch.no_grad():
            if c.double_dqn:
                best = self.q(nxt).argmax(1, keepdim=True)
                q_next = self.q_target(nxt).gather(1, best).squeeze(1)
            else:
                q_next = self.q_target(nxt).max(1).values
            return rew + disc * (1.0 - done) * q_next

    def update(self):
        c = self.cfg
        if self.prioritized:
            obs, act, rew, nxt, done, disc, w, idx = self.buffer.sample_full(c.batch_size, self.beta())
        else:
            obs, act, rew, nxt, done, disc = self.buffer.sample_full(c.batch_size)
            w = idx = None
        q_sa = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        target = self.td_targets(rew, nxt, done, disc)
        per_sample = nn.functional.smooth_l1_loss(q_sa, target, reduction="none")
        loss = (per_sample * w).mean() if w is not None else per_sample.mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c.grad_clip)
        self.opt.step()
        if idx is not None:
            self.buffer.update_priorities(idx, (q_sa - target).detach().numpy())
        self.updates += 1
        if self.updates % c.target_update_interval == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def state_dict(self):
        return {"q": self.q.state_dict(), "q_target": self.q_target.state_dict(),
                "opt": self.opt.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd, weights_only=False):
        self.q.load_state_dict(sd["q"])
        self.q_target.load_state_dict(sd.get("q_target", sd["q"]))
        if not weights_only and "opt" in sd:
            self.opt.load_state_dict(sd["opt"])
            self.updates = sd.get("updates", 0)


class NStepAccumulator:
    """Turns a stream of 1-step transitions into k-step ones:
        (s_t, a_t, r_t + g r_{t+1} + ... + g^{k-1} r_{t+k-1}, s_{t+k}, terminal, g^k).
    At an episode end the remaining (shorter) returns are flushed; a terminal state ends the
    return (done = 1), a time-limit truncation bootstraps from the last observation (done = 0)."""

    def __init__(self, n, gamma):
        self.n, self.gamma = max(1, int(n)), gamma
        self.items = []

    def push(self, obs, action, reward, next_obs, terminated, truncated):
        self.items.append((obs, action, reward))
        out = []
        if len(self.items) == self.n and not (terminated or truncated):
            out.append(self._emit(next_obs, False))
            self.items.pop(0)
        if terminated or truncated:
            while self.items:
                out.append(self._emit(next_obs, terminated))
                self.items.pop(0)
        return out

    def _emit(self, next_obs, terminated):
        ret, g = 0.0, 1.0
        for _, _, r in self.items:
            ret += g * r
            g *= self.gamma
        obs, action, _ = self.items[0]
        return obs, action, ret, next_obs, terminated, g
