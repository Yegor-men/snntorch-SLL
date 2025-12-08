# snnTorch SLL

**Status:** 🔁 Superseded

**Last meanigful update:** [2025-06-01]

### Context
Trying to get a model to learn to play Flappy Bird from a single, long lifetime, thus getting Single Lifetime Learning (SLL). No batches, no rewinds, no storing of the autograd graph over time.

### How it works
The model records a certain amount of timesteps into the past. Based on if it's flying through the pipes or hitting them, it gets a positive or negative decayed reward for all these timesteps.

### Archival reason
It did not work, and I had massive issues with the autograd graph, in that I don't want to clear it, but selectively delete old nodes, and thus keep a running history, but that's not possible.
