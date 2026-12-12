# Examples

Grouped by topic. Run them as modules from the repository root, so that `nova`
can be imported:

| Example | Shows |
|---|---|
| `python -m examples.training.mlp` | Training a small MLP and plotting its loss |
| `python -m examples.memory.profile_training_step` | Tracing allocator usage and mapping the memory pool |

Generated files go in an `output/` folder beside the example, which git ignores.
To add an example, put it in the folder for its topic, or create a new one.
