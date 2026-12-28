"""IA de la voiture autonome : Deep Q-Network avec Experience Replay et réseau cible."""

from __future__ import annotations

import math
import random
from   pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Point de sauvegarde à côté du script, indépendant du dossier de lancement.
CHECKPOINT_PATH        = Path(__file__).resolve().with_name("last_brain.pth")
TEMPERATURE            = 25.0   # Température modérée pour éviter le verrouillage prématuré.
TARGET_UPDATE_INTERVAL = 250    # Synchronisation périodique du réseau cible (en pas de learn).
WARMUP_STEPS           = 400    # Exploration uniforme initiale pour diversifier les transitions.


class Network(nn.Module):
    """Perceptron à une couche cachée qui approxime Q(s, ·)."""

    def __init__(self, input_size: int, nb_action: int, hidden_size: int = 30) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, nb_action)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(state)))


class ReplayMemory:
    """Tampon circulaire de transitions (s, s', a, r, done)."""

    def __init__(self, capacity: int) -> None:
        self.capacity  = capacity
        self.memory    = []
        self._position = 0

    def __len__(self) -> int:
        return len(self.memory)

    def push(self, event: tuple) -> None:
        # Écrasement de la plus ancienne transition : O(1), contrairement à `del liste[0]`.
        if len(self.memory) < self.capacity:
            self.memory.append(event)
        else:
            self.memory[self._position] = event
        self._position = (self._position + 1) % self.capacity

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Renvoie (états, états suivants, actions, récompenses, masques done)."""
        batch = random.sample(self.memory, batch_size)
        return tuple(torch.cat(field, dim=0) for field in zip(*batch))


class Dqn:
    """Agent Deep Q-Learning avec réseau cible, exploration d'amorçage et gestion de done."""

    def __init__(self, input_size: int, nb_action: int, gamma: float) -> None:
        self.gamma         = gamma
        self.nb_action     = nb_action
        self.reward_window = []
        self.model         = Network(input_size, nb_action)
        self.target_model  = Network(input_size, nb_action)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.memory        = ReplayMemory(100_000)
        self.optimizer     = optim.Adam(self.model.parameters(), lr=0.001)
        self.learn_steps   = 0
        self.total_steps   = 0

        # Zéros explicites : `torch.Tensor(n)` laissait de la mémoire non initialisée.
        self.last_state  = torch.zeros(1, input_size)
        self.last_action = 0
        self.last_reward = 0.0
        self.last_done   = False

    def select_action(self, state: torch.Tensor, eval_mode: bool = False) -> int:
        """Échantillonne une action (ou argmax en mode évaluation déterministe)."""
        if eval_mode:
            with torch.no_grad():
                return int(self.model(state).argmax(dim=1).item())

        self.total_steps += 1
        eps = max(0.05, 0.40 * math.exp(-self.total_steps / 2500.0))
        if self.total_steps <= WARMUP_STEPS or random.random() < eps:
            return random.randrange(self.nb_action)

        with torch.no_grad():
            probs = F.softmax(self.model(state) * TEMPERATURE, dim=1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def learn(
        self,
        batch_state      : torch.Tensor,
        batch_next_state : torch.Tensor,
        batch_reward     : torch.Tensor,
        batch_action     : torch.Tensor,
        batch_done       : torch.Tensor,
    ) -> None:
        outputs = self.model(batch_state).gather(1, batch_action.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_outputs = self.target_model(batch_next_state).max(1)[0]
            target       = batch_reward + self.gamma * next_outputs * (1.0 - batch_done)

        td_loss = F.smooth_l1_loss(outputs, target)
        self.optimizer.zero_grad()
        td_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % TARGET_UPDATE_INTERVAL == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    def update(
        self,
        reward     : float,
        new_signal : list[float],
        done       : bool = False,
        eval_mode  : bool = False,
    ) -> int:
        new_state = torch.tensor(new_signal, dtype=torch.float32).unsqueeze(0)
        if not eval_mode:
            self.memory.push((
                self.last_state,
                new_state,
                torch.tensor([self.last_action], dtype=torch.long),
                torch.tensor([self.last_reward], dtype=torch.float32),
                torch.tensor([1.0 if self.last_done else 0.0], dtype=torch.float32),
            ))

        action = self.select_action(new_state, eval_mode=eval_mode)

        if not eval_mode and len(self.memory) > 100:
            batch_state, batch_next_state, batch_action, batch_reward, batch_done = self.memory.sample(100)
            self.learn(batch_state, batch_next_state, batch_reward, batch_action, batch_done)

        self.last_action = action
        self.last_state  = new_state
        self.last_reward = reward
        self.last_done   = done

        self.reward_window.append(reward)
        if len(self.reward_window) > 1000:
            del self.reward_window[0]
        return action

    def score(self) -> float:
        """Moyenne glissante non biaisée des 1 000 dernières récompenses."""
        if not self.reward_window:
            return 0.0
        return sum(self.reward_window) / len(self.reward_window)

    def save(self) -> None:
        torch.save(
            {
                "state_dict"        : self.model.state_dict(),
                "target_state_dict" : self.target_model.state_dict(),
                "optimizer"         : self.optimizer.state_dict(),
                "learn_steps"       : self.learn_steps,
                "total_steps"       : self.total_steps,
            },
            CHECKPOINT_PATH,
        )

    def load(self) -> None:
        if not CHECKPOINT_PATH.is_file():
            print("Aucun point de sauvegarde trouvé.")
            return

        print("Chargement du point de sauvegarde…")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"])
        if "target_state_dict" in checkpoint:
            self.target_model.load_state_dict(checkpoint["target_state_dict"])
        else:
            self.target_model.load_state_dict(checkpoint["state_dict"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.learn_steps = int(checkpoint.get("learn_steps", 0))
        self.total_steps = int(checkpoint.get("total_steps", 0))
        print("Terminé.")