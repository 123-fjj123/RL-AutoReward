import torch
from torch_util import Module
import torch.nn as nn
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class Actor(Module):
    # 创建actor网络
    def __init__(self, state_dim, action_dim, hidden_sizes=128, min_log_std=-10.0, max_log_std=10.0):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_sizes).to(device)
        self.fc2 = nn.Linear(hidden_sizes, hidden_sizes).to(device)

        self.mu_head = nn.Linear(hidden_sizes, action_dim).to(device)
        self.log_std_head = nn.Linear(hidden_sizes, action_dim).to(device)

        # 限制log方差
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std

    def forward(self, x):
        x = F.tanh(self.fc1(x))
        x = F.tanh(self.fc2(x))

        mu = self.mu_head(x)
        std = torch.exp(torch.clamp(self.log_std_head(x), self.min_log_std, self.max_log_std)).sqrt()

        # action = mu + std * torch.randn_like(mu)
        action = mu + 0.5 * std * torch.randn_like(mu)
        action = torch.clamp(action, -3.0, 3.0)
        return mu, std, action






