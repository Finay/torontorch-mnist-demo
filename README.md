# mnist-torontorch

Trains an MNIST digit classifier with [torontorch](https://github.com/Finay/torontorch),
a small Java tensor/autograd library. The model is a 784 → 128 → 10 MLP trained with plain
SGD and cross-entropy loss. It reaches about **96.7% test accuracy after 5 epochs** on the CPU
(roughly 15–20 s per epoch).

## Requirements

- JDK 17+ and Maven
- The [GitHub CLI](https://cli.github.com/), logged in with the `read:packages` scope.
  torontorch is published to GitHub Packages, which needs a token even for public packages:

  ```
  gh auth refresh -h github.com -s read:packages
  ```

`run.sh` reads your token from `gh auth token` and passes it to Maven through environment
variables (see `settings.xml`). Nothing is written to disk.

## Usage

```
./run.sh train                      # 3 epochs with the defaults
./run.sh train --epochs 5 --lr 0.05
./run.sh test                       # unit tests
```

The first run downloads MNIST into `data/mnist/` (cached afterwards).

| Flag | Default | Meaning |
|---|---|---|
| `--epochs N` | 3 | Passes over the training set (use 0 with `--load` to only evaluate) |
| `--lr F` | 0.05 | SGD learning rate |
| `--batch N` | 32 | Examples per weight update |
| `--hidden N` | 128 | Hidden layer width |
| `--seed N` | 42 | Seeds weight init and batch sampling |
| `--train-limit N` | all | Examples per epoch, for quick runs |
| `--eval-limit N` | all | Test examples to evaluate on |
| `--data DIR` | `data/mnist` | Where MNIST is cached |
| `--save FILE` | `model.bin` | Where to write the trained weights |
| `--load FILE` | none | Load weights before training or evaluating |

Evaluate a saved model: `./run.sh train --epochs 0 --load model.bin`.

## How it works

Almost everything is torontorch:

- **Model:** `Sequential` of `Linear` and `ReLU` modules. `Linear` initialises its weights with a
  seeded He init, so `--seed` makes runs reproducible.
- **Loss:** `Functions.cross_entropy_loss`, which uses a numerically stable log-softmax.
- **Autograd:** each example goes through the model on its own, the per-example losses are
  added with `TensorOps.add` and averaged with `TensorOps.multiply`, and one `backward()` on that
  mean produces the minibatch gradient.
- **Saving:** `Module.toFile` and `Module.fromFile`.
- **Data:** `MNISTLoader` downloads and serves random batches.

The app only adds what torontorch does not have:

- `Sgd`: `w -= lr * grad`, computed with `TensorOps` and copied into the parameter's storage,
  because torontorch's in-place ops refuse tensors that require grad. It then clears the gradients.
- `Trainer`: turns flat example arrays into `[features, 1]` columns (torontorch has no reshape
  and its `matmul` works on columns) and builds the minibatch graph above. It also evaluates
  accuracy with an argmax over the logits.
- `TrainMNIST`: the command line entry point.

## Dependency version

torontorch is read only from GitHub Packages. The version is set by `torontorch.version` in
`pom.xml` (currently `0.2.1`, the first release with the `[out, 1]` bias `Linear`, `nn.ReLU`
and the stable cross-entropy; 0.2.0 has none of these).
