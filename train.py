import torch
import torch.nn as nn
import torch.nn.functional as F

# The GPT model is provided for you. It returns raw logits (not probabilities).
# You only need to implement the training loop below.

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:
        # Train the GPT model using AdamW and cross_entropy loss.
        # For each epoch: seed with torch.manual_seed(epoch),
        # sample batches from data, run forward/backward, update weights.
        # Return the final loss rounded to 4 decimals.
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        for step in range(epochs):
            torch.manual_seed(step)
            optimizer.zero_grad()
            indices = torch.randint(0, data.size(-1)-context_length, (batch_size,))
            X = torch.stack([data[i:i+context_length] for i in indices])
            Y = torch.stack([data[i+1:context_length + i+1] for i in indices])
            logits = model(X)
            B,T,C = logits.shape
            logits_flat = logits.reshape(B*T, C)
            Y_flat = Y.reshape(B*T)
            loss = F.cross_entropy(logits_flat, Y_flat)
            loss.backward()
            optimizer.step()
        return round(loss.item(), 4)